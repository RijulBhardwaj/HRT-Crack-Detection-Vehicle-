"""One-off: export dronefreak/rdd2022-rfdetr-nano (Apache-2.0) to a weight-only fp16 ONNX file.

    pip install rfdetr huggingface_hub onnx onnxruntime onnxscript
    python tools/export_road_damage.py weights/rdd2022_rfdetr_nano_fp16.onnx

Weights are stored as float16 and cast back to float32 at load time (Cast nodes), so compute stays
float32 on CPU and the file is about half the size (fits in a normal git push).
"""

import sys
import tempfile

import numpy as np
import onnx
from huggingface_hub import hf_hub_download
from onnx import TensorProto, helper, numpy_helper

REPO = "dronefreak/rdd2022-rfdetr-nano"
REVISION = "dbcbce5ac450532ab810125ea2db4da6eefeb506"  # pinned: the exported weights are exactly this commit


def to_fp16_weights(model: onnx.ModelProto, min_size: int = 1024) -> onnx.ModelProto:
    g = model.graph
    casts, kept = [], []
    for init in g.initializer:
        if init.data_type == TensorProto.FLOAT and int(np.prod(init.dims)) >= min_size:
            arr = numpy_helper.to_array(init)
            small = numpy_helper.from_array(arr.astype(np.float16), init.name + "__fp16")
            kept.append(small)
            casts.append(
                helper.make_node(
                    "Cast", [small.name], [init.name], to=TensorProto.FLOAT, name="cast_" + init.name
                )
            )
        else:
            kept.append(init)
    del g.initializer[:]
    g.initializer.extend(kept)
    nodes = list(g.node)
    del g.node[:]
    g.node.extend(casts + nodes)
    return model


def main(out: str) -> None:
    import rfdetr

    ckpt = hf_hub_download(REPO, "checkpoint_best_total.pth", revision=REVISION)
    net = rfdetr.RFDETRNano(pretrain_weights=ckpt)
    with tempfile.TemporaryDirectory() as d:
        net.export(output_dir=d)
        model = onnx.load(f"{d}/rfdetr-nano.onnx")
    onnx.save(to_fp16_weights(model), out)
    print("saved", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "weights/rdd2022_rfdetr_nano_fp16.onnx")
