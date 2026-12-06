#!/usr/bin/env python3
"""Convert an FP32 Mel-Band RoFormer ONNX model to mixed FP16 (~473 MB).

Only the transformer backbone (`/model/...`) weights and activations are converted
to FP16; the STFT, band normalization (`ScatterElements`), complex mask multiply,
and iSTFT subgraphs stay in pure FP32 so phase reconstruction and CPU fallback
remain numerically clean without NaN/Inf artifacts.
"""

from __future__ import annotations

import argparse
import os
import warnings
from pathlib import Path

import onnx
from onnx import TensorProto, helper, shape_inference
from onnxconverter_common import float16


def default_models_dir() -> Path:
    override = os.environ.get("MAYBE_LYRICS_MODELS_DIR")
    if override:
        return Path(override)
    data_home = os.environ.get("XDG_DATA_HOME")
    base = Path(data_home) if data_home else Path.home() / ".local" / "share"
    return base / "maybe-lyrics" / "models"


def convert_roformer_fp16(src: Path, dst: Path) -> None:
    if not src.is_file():
        raise FileNotFoundError(f"Source FP32 ONNX model not found: {src}")

    print(f"Loading FP32 model: {src} ({src.stat().st_size / (1024 * 1024):.1f} MiB)")
    model = onnx.load(str(src))
    model = shape_inference.infer_shapes(model)

    outer_nodes = [n for n in model.graph.node if not n.name.startswith("/model/")]
    outer_inputs = {inp for n in outer_nodes for inp in n.input}

    # Keep any `/model/Constant` only consumed outside `/model/` untouched in outer FP32.
    model_nodes = []
    model_node_ids = set()
    for node in model.graph.node:
        if node.name.startswith("/model/"):
            if node.op_type == "Constant" and all(out in outer_inputs for out in node.output):
                outer_nodes.append(node)
            else:
                model_nodes.append(node)
                model_node_ids.add(id(node))

    model_node_inputs = {inp for n in model_nodes for inp in n.input}
    model_node_outputs = {out for n in model_nodes for out in n.output}
    model_inits = [i for i in model.graph.initializer if i.name in model_node_inputs]
    outer_inits = [i for i in model.graph.initializer if i.name not in model_node_inputs]

    vinfo_map = {v.name: v for v in model.graph.value_info}
    in_name = "/Gather_1_output_0"
    out_name = "/model/Transpose_13_output_0"
    if in_name not in vinfo_map or out_name not in vinfo_map:
        raise RuntimeError(
            "Model does not match the expected `smank/mel-band-roformer-vocals-onnx` "
            f"backbone boundaries ({in_name} -> {out_name})."
        )

    sub_graph = helper.make_graph(
        nodes=model_nodes,
        name="roformer_backbone",
        inputs=[vinfo_map[in_name]],
        outputs=[vinfo_map[out_name]],
        initializer=model_inits,
        value_info=[
            v
            for v in model.graph.value_info
            if v.name in model_node_outputs and v.name != out_name
        ],
    )
    sub_model = helper.make_model(
        sub_graph, opset_imports=model.opset_import, ir_version=model.ir_version
    )

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message=r"the float32 number .* will be truncated to .*"
        )
        sub_fp16 = float16.convert_float_to_float16(
            sub_model,
            min_positive_val=1e-7,
            max_finite_val=65504.0,
            keep_io_types=True,
            op_block_list=list(float16.DEFAULT_OP_BLOCK_LIST),
            disable_shape_infer=False,
        )

    # Fix RoPE `Cast` nodes whose inferred `value_info` target is already FLOAT16.
    sub_outputs = {o.name for o in sub_fp16.graph.output}
    sub_vinfo_types = {
        v.name: v.type.tensor_type.elem_type
        for v in sub_fp16.graph.value_info
        if v.type.HasField("tensor_type")
    }
    fixed_casts = 0
    for node in sub_fp16.graph.node:
        if node.op_type == "Cast" and len(node.output) == 1:
            out_tensor = node.output[0]
            if (
                out_tensor not in sub_outputs
                and sub_vinfo_types.get(out_tensor) == TensorProto.FLOAT16
            ):
                for attr in node.attribute:
                    if attr.name == "to" and attr.i == TensorProto.FLOAT:
                        attr.i = TensorProto.FLOAT16
                        fixed_casts += 1

    merged_nodes = []
    inserted = False
    for node in model.graph.node:
        if id(node) in model_node_ids:
            if not inserted:
                merged_nodes.extend(sub_fp16.graph.node)
                inserted = True
        else:
            merged_nodes.append(node)

    del model.graph.node[:]
    model.graph.node.extend(merged_nodes)
    del model.graph.initializer[:]
    model.graph.initializer.extend(outer_inits + list(sub_fp16.graph.initializer))

    sub_outputs_all = {out for n in sub_fp16.graph.node for out in n.output}
    merged_vi = list(sub_fp16.graph.value_info)
    seen = {v.name for v in merged_vi}
    for vi in vinfo_map.values():
        if vi.name not in seen and vi.name not in sub_outputs_all:
            merged_vi.append(vi)
            seen.add(vi.name)
    del model.graph.value_info[:]
    model.graph.value_info.extend(merged_vi)

    float16.sort_topology(model.graph)
    onnx.checker.check_model(model)

    dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(dst))
    print(
        f"Saved FP16 ONNX model: {dst} ({dst.stat().st_size / (1024 * 1024):.1f} MiB, "
        f"fixed_casts={fixed_casts})"
    )


def main() -> None:
    models_dir = default_models_dir()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input",
        nargs="?",
        type=Path,
        default=models_dir / "melband_roformer_vocals.onnx",
        help="Input FP32 ONNX model path",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=models_dir / "melband_roformer_vocals_fp16.onnx",
        help="Output FP16 ONNX model path",
    )
    args = parser.parse_args()
    convert_roformer_fp16(args.input, args.output)


if __name__ == "__main__":
    main()
