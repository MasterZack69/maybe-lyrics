{
  description = "Neural lyrics synchronization environment using MBRoformer, OpenAI Whisper, and TTML in Rust";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    systems.url = "github:nix-systems/default-linux";
  };

  outputs =
    {
      self,
      nixpkgs,
      systems,
      ...
    }:
    let
      eachSystem = nixpkgs.lib.genAttrs (import systems);

      mkOnnxruntimeGpu =
        pkgs:
        pkgs.stdenv.mkDerivation {
          pname = "onnxruntime-gpu";
          version = "1.31.1";

          src = pkgs.fetchurl {
            url = "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.gpu.linux/1.31.1/microsoft.ml.onnxruntime.gpu.linux.1.31.1.nupkg";
            hash = "sha256-z7UxW4f4EtjZEZQHXrSqs8v9l6ky8rVsm/pB42CHxKI=";
          };

          dontUnpack = true;

          nativeBuildInputs = with pkgs; [
            unzip
            autoPatchelfHook
            autoAddDriverRunpath
          ];

          buildInputs =
            with pkgs;
            [
              stdenv.cc.cc.lib
            ]
            ++ (with pkgs.cudaPackages; [
              cuda_cudart
              libcublas
              libcurand
              libcufft
              cuda_nvrtc
              cudnn
            ]);

          autoPatchelfIgnoreMissingDeps = [ "libcuda.so.1" ];

          installPhase = ''
            runHook preInstall
            mkdir -p $out/lib
            unzip -j -q "$src" \
              "runtimes/linux-x64/native/libonnxruntime.so" \
              "runtimes/linux-x64/native/libonnxruntime_providers_cuda.so" \
              "runtimes/linux-x64/native/libonnxruntime_providers_shared.so" \
              -d "$out/lib"
            chmod 755 $out/lib/*.so
            runHook postInstall
          '';
        };

      mkPackage =
        {
          pkgs,
          vulkanSupport ? false,
          cudaSupport ? false,
        }:
        let
          onnxruntimePkg = if cudaSupport then mkOnnxruntimeGpu pkgs else pkgs.onnxruntime;
          cudaRuntimeLibs = pkgs.lib.optionals cudaSupport (
            with pkgs.cudaPackages;
            [
              cuda_cudart
              libcublas
              libcurand
              libcufft
              cuda_nvrtc
              cudnn
            ]
          );
          cudaBuildLibs = pkgs.lib.optionals cudaSupport (
            with pkgs.cudaPackages;
            [
              cccl
              cuda_nvml_dev
              cuda_cudart
              cuda_culibos
              libcublas
              libcurand
              libcufft
              cuda_nvrtc
              cudnn
            ]
          );
        in
        pkgs.rustPlatform.buildRustPackage {
          pname = "maybe-lyrics";
          version = "0.1.0";
          src = ./.;
          cargoLock.lockFile = ./Cargo.lock;

          buildFeatures =
            pkgs.lib.optionals vulkanSupport [ "vulkan" ] ++ pkgs.lib.optionals cudaSupport [ "cuda" ];

          nativeBuildInputs =
            with pkgs;
            [
              pkg-config
              cmake
              clang
              gitMinimal
              rustPlatform.bindgenHook
              makeBinaryWrapper
            ]
            ++ pkgs.lib.optionals vulkanSupport [
              shaderc
              vulkan-headers
              vulkan-loader
              spirv-headers
            ]
            ++ pkgs.lib.optionals cudaSupport [
              pkgs.cudaPackages.cuda_nvcc
              pkgs.autoAddDriverRunpath
            ];

          buildInputs = [
            onnxruntimePkg
          ]
          ++ pkgs.lib.optionals vulkanSupport (
            with pkgs;
            [
              vulkan-headers
              vulkan-loader
            ]
          )
          ++ cudaBuildLibs;

          env = {
            LIBCLANG_PATH = "${pkgs.lib.getLib pkgs.llvmPackages.libclang}/lib";
            ORT_STRATEGY = "system";
            ORT_LIB_LOCATION = "${pkgs.lib.getLib onnxruntimePkg}/lib";
            ORT_PREFER_DYNAMIC_LINK = "1";
            ORT_DYLIB_PATH = "${pkgs.lib.getLib onnxruntimePkg}/lib/libonnxruntime.so";
          }
          // pkgs.lib.optionalAttrs cudaSupport {
            CMAKE_CUDA_ARCHITECTURES = "75;80;86;89;90";
            CUDA_PATH = "${pkgs.cudaPackages.cuda_nvcc}";
          };

          preBuild = ''
            export CMAKE_BUILD_PARALLEL_LEVEL=$NIX_BUILD_CORES
          ''
          + pkgs.lib.optionalString vulkanSupport ''
            export VULKAN_SDK="${pkgs.shaderc.bin}"
            export CMAKE_PREFIX_PATH="${pkgs.spirv-headers}''${CMAKE_PREFIX_PATH:+:''${CMAKE_PREFIX_PATH}}"
            export NIX_CFLAGS_COMPILE="-isystem ${pkgs.spirv-headers}/include ''${NIX_CFLAGS_COMPILE:-}"
          ''
          + pkgs.lib.optionalString cudaSupport ''
            export RUSTFLAGS="-L native=${pkgs.cudaPackages.cuda_cudart}/lib/stubs -L native=${pkgs.cudaPackages.cuda_culibos}/lib ''${RUSTFLAGS:-}"
            export NIX_LDFLAGS="-L${pkgs.cudaPackages.cuda_cudart}/lib/stubs -L${pkgs.cudaPackages.cuda_culibos}/lib ''${NIX_LDFLAGS:-}"
          '';

          postInstall = ''
            wrapProgram $out/bin/maybe-lyrics \
              --set ORT_DYLIB_PATH "${pkgs.lib.getLib onnxruntimePkg}/lib/libonnxruntime.so" \
              --prefix LD_LIBRARY_PATH : "${
                pkgs.lib.makeLibraryPath (
                  [ onnxruntimePkg ] ++ pkgs.lib.optionals vulkanSupport [ pkgs.vulkan-loader ] ++ cudaRuntimeLibs
                )
              }${pkgs.lib.optionalString cudaSupport ":/run/opengl-driver/lib"}" \
              --prefix PATH : "${pkgs.lib.makeBinPath [ pkgs.ffmpeg-headless ]}"
          '';

          # CUDA builds link libcuda.so.1, which is provided by the host driver outside the sandbox.
          doCheck = !cudaSupport;

          meta = {
            description = "Neural lyrics synchronization CLI using MBRoformer and OpenAI Whisper with TTML output";
            homepage = "https://github.com/MasterZack69/maybe-lyrics";
            license = pkgs.lib.licenses.agpl3Only;
            platforms = pkgs.lib.platforms.linux;
            mainProgram = "maybe-lyrics";
          };
        };
    in
    {
      packages = eachSystem (
        system:
        let
          pkgs = import nixpkgs { inherit system; };
          pkgsCuda = import nixpkgs {
            inherit system;
            config.allowUnfree = true;
          };
        in
        {
          default = mkPackage { inherit pkgs; };
          vulkan = mkPackage {
            inherit pkgs;
            vulkanSupport = true;
          };
        }
        // nixpkgs.lib.optionalAttrs (system == "x86_64-linux") {
          cuda = mkPackage {
            pkgs = pkgsCuda;
            cudaSupport = true;
          };
        }
      );

      checks = eachSystem (
        system:
        let
          pkgs = import nixpkgs { inherit system; };
        in
        {
          default = self.packages.${system}.default;
          clippy = self.packages.${system}.default.overrideAttrs (old: {
            pname = "maybe-lyrics-clippy";
            nativeBuildInputs = old.nativeBuildInputs ++ [ pkgs.clippy ];
            buildPhase = ''
              runHook preBuild
              cargo clippy --all-targets -- -D warnings
              runHook postBuild
            '';
            installPhase = ''
              touch $out
            '';
            doCheck = false;
            doInstallCheck = false;
            postInstall = "";
          });
        }
      );

      apps = eachSystem (
        system:
        {
          default = {
            type = "app";
            program = "${self.packages.${system}.default}/bin/maybe-lyrics";
          };
          vulkan = {
            type = "app";
            program = "${self.packages.${system}.vulkan}/bin/maybe-lyrics";
          };
        }
        // nixpkgs.lib.optionalAttrs (system == "x86_64-linux") {
          cuda = {
            type = "app";
            program = "${self.packages.${system}.cuda}/bin/maybe-lyrics";
          };
        }
      );

      formatter = eachSystem (system: nixpkgs.legacyPackages.${system}.nixfmt);

      devShells = eachSystem (
        system:
        let
          pkgs = import nixpkgs { inherit system; };
        in
        {
          default = pkgs.mkShell {
            nativeBuildInputs = with pkgs; [
              pkg-config
              cmake
              clang
              gitMinimal
              rustPlatform.bindgenHook
              shaderc
              vulkan-headers
              vulkan-loader
              spirv-headers
            ];

            packages = with pkgs; [
              rustc
              cargo
              clippy
              rustfmt
              rust-analyzer
              ffmpeg-headless
              whisper-cpp
              nixfmt
            ];

            buildInputs = with pkgs; [
              onnxruntime
              vulkan-headers
              vulkan-loader
            ];

            env = {
              LIBCLANG_PATH = "${pkgs.lib.getLib pkgs.llvmPackages.libclang}/lib";
              ORT_STRATEGY = "system";
              ORT_LIB_LOCATION = "${pkgs.lib.getLib pkgs.onnxruntime}/lib";
              ORT_PREFER_DYNAMIC_LINK = "1";
              ORT_DYLIB_PATH = "${pkgs.lib.getLib pkgs.onnxruntime}/lib/libonnxruntime.so";
              VULKAN_SDK = "${pkgs.shaderc.bin}";
              CMAKE_PREFIX_PATH = "${pkgs.spirv-headers}";
              LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [
                pkgs.onnxruntime
                pkgs.vulkan-loader
              ];
              RUST_SRC_PATH = "${pkgs.rustPlatform.rustLibSrc}";
            };

            shellHook = ''
              export CMAKE_BUILD_PARALLEL_LEVEL=''${NIX_BUILD_CORES:-$(nproc)}
              export NIX_CFLAGS_COMPILE="-isystem ${pkgs.spirv-headers}/include ''${NIX_CFLAGS_COMPILE:-}"
            '';
          };
        }
      );
    };
}
