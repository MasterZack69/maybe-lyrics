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

      mkPackage =
        {
          pkgs,
          vulkanSupport ? false,
        }:
        pkgs.rustPlatform.buildRustPackage {
          pname = "maybe-lyrics";
          version = "0.1.0";
          src = ./.;
          cargoLock.lockFile = ./Cargo.lock;

          buildFeatures = pkgs.lib.optionals vulkanSupport [ "vulkan" ];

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
            ];

          buildInputs =
            with pkgs;
            [
              onnxruntime
            ]
            ++ pkgs.lib.optionals vulkanSupport [
              vulkan-headers
              vulkan-loader
            ];

          env = {
            LIBCLANG_PATH = "${pkgs.lib.getLib pkgs.llvmPackages.libclang}/lib";
            ORT_STRATEGY = "system";
            ORT_LIB_LOCATION = "${pkgs.lib.getLib pkgs.onnxruntime}/lib";
            ORT_PREFER_DYNAMIC_LINK = "1";
            ORT_DYLIB_PATH = "${pkgs.lib.getLib pkgs.onnxruntime}/lib/libonnxruntime.so";
          };

          preBuild = ''
            export CMAKE_BUILD_PARALLEL_LEVEL=$NIX_BUILD_CORES
          ''
          + pkgs.lib.optionalString vulkanSupport ''
            export VULKAN_SDK="${pkgs.shaderc.bin}"
            export CMAKE_PREFIX_PATH="${pkgs.spirv-headers}''${CMAKE_PREFIX_PATH:+:''${CMAKE_PREFIX_PATH}}"
            export NIX_CFLAGS_COMPILE="-isystem ${pkgs.spirv-headers}/include ''${NIX_CFLAGS_COMPILE:-}"
          '';

          postInstall = ''
            wrapProgram $out/bin/maybe-lyrics \
              --set-default ORT_DYLIB_PATH "${pkgs.lib.getLib pkgs.onnxruntime}/lib/libonnxruntime.so" \
              --prefix LD_LIBRARY_PATH : "${
                pkgs.lib.makeLibraryPath (
                  [ pkgs.onnxruntime ] ++ pkgs.lib.optionals vulkanSupport [ pkgs.vulkan-loader ]
                )
              }" \
              --prefix PATH : "${pkgs.lib.makeBinPath [ pkgs.ffmpeg-headless ]}"
          '';

          doCheck = true;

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
        in
        {
          default = mkPackage { inherit pkgs; };
          vulkan = mkPackage {
            inherit pkgs;
            vulkanSupport = true;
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

      apps = eachSystem (system: {
        default = {
          type = "app";
          program = "${self.packages.${system}.default}/bin/maybe-lyrics";
        };
        vulkan = {
          type = "app";
          program = "${self.packages.${system}.vulkan}/bin/maybe-lyrics";
        };
      });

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
