"""Build experimental CPU copies outside the deployment tree."""
import sys
from pathlib import Path
from onnxruntime.quantization import quantize_dynamic, QuantType

root = Path('exercise-agent-rubikpi/models')
for src in [*sorted(root.glob('*/end2end.onnx')), root/'humanseg/model.onnx',
            next(Path('stt_and_tts/.runtime/models').glob('vits*/*.onnx'))]:
    output = Path(sys.argv[1]) / (src.parent.name + '-u8.onnx')
    quantize_dynamic(str(src), str(output), weight_type=QuantType.QUInt8,
                     op_types_to_quantize=['MatMul', 'Conv'])
