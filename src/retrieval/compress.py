"""Makes the small copy of the embedding model that ``EMBEDDING_BACKEND=compact`` runs.

    python -m src.retrieval.compress <folder>

The published ONNX model stores 16-bit weights and is expanded to 32 bits in
memory. This stores them in 8 bits, which halves the file and cuts the memory
it needs from about 600 MB to 190 MB. Only questions are embedded with it:
the library's own vectors stay those of the full model. ``Dockerfile.light``
runs this while building; it needs the ``onnx`` package, which the site does
not.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

REPOSITORY = "Qdrant/bge-base-en-v1.5-onnx-Q"
REVISION = "199291fdd1aa89faf9c20b722dc72ad5e17aa0d0"


def compress(source: Path, target: Path) -> None:
    """Write an 8-bit copy of the 16-bit ONNX model at ``source`` to ``target``."""
    import onnx
    from onnx import TensorProto, numpy_helper
    from onnxruntime.quantization import QuantType, quantize_dynamic

    model = onnx.load(str(source))
    graph = model.graph

    def widen(tensor: TensorProto) -> None:
        if tensor.data_type == TensorProto.FLOAT16:
            values = numpy_helper.to_array(tensor).astype(np.float32)
            tensor.CopyFrom(numpy_helper.from_array(values, tensor.name))

    # The quantiser only reads 32-bit weights.
    for tensor in graph.initializer:
        widen(tensor)
    for node in graph.node:
        for attribute in node.attribute:
            if node.op_type == "Cast" and attribute.name == "to":
                if attribute.i == TensorProto.FLOAT16:
                    attribute.i = TensorProto.FLOAT
            elif attribute.HasField("t"):
                widen(attribute.t)
    for value in [*graph.value_info, *graph.input, *graph.output]:
        if value.type.tensor_type.elem_type == TensorProto.FLOAT16:
            value.type.tensor_type.elem_type = TensorProto.FLOAT

    with tempfile.TemporaryDirectory() as tmp:
        wide = Path(tmp) / "wide.onnx"
        onnx.save(model, str(wide))
        quantize_dynamic(
            str(wide),
            str(target),
            weight_type=QuantType.QUInt8,
            op_types_to_quantize=["Attention", "MatMul", "Gather"],
        )


def main(folder: Path) -> None:
    """Download the published model and write the small copy into ``folder``."""
    from huggingface_hub import hf_hub_download

    folder.mkdir(parents=True, exist_ok=True)
    source, tokenizer = (
        Path(hf_hub_download(REPOSITORY, name, revision=REVISION))
        for name in ("model_optimized.onnx", "tokenizer.json")
    )
    compress(source, folder / "model.onnx")
    shutil.copyfile(tokenizer, folder / "tokenizer.json")
    print(f"wrote {folder / 'model.onnx'}: {(folder / 'model.onnx').stat().st_size >> 20} MB")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
