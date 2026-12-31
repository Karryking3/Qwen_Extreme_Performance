from pathlib import Path
from difflib import unified_diff

def emit(name, file, marker, extra):
    path, = Path("base").rglob(file)
    src = path.read_text()
    assert src.count(marker) == 1
    dst = src.replace(marker, marker + extra)
    compile(dst, file, "exec")
    rel = str(path.relative_to("base"))
    Path(name+".patch").write_text("".join(unified_diff(src.splitlines(True), dst.splitlines(True), "a/"+rel, "b/"+rel)))

emit("W1-C", "w4a4_mxfp4.py", "            layer.w2_weight_scale.data = layer.w2_weight_scale.data.transpose(1, 2)\n", '''
            import os

            mode = os.getenv("Q4_D_NZ", "")
            if mode in ("check", "1") and not self._swiglu_oai_weight_ready:
                for key, shape in (("w13_weight", (256, 1024, 1024)), ("w2_weight", (256, 256, 2048))):
                    param = getattr(layer, key)
                    if param.shape != shape or param.dtype != torch.uint8:
                        continue
                    base = param.detach().transpose(1, 2).contiguous()
                    nz = torch_npu.npu_format_cast(base, 29)
                    if mode == "check":
                        restored = torch_npu.npu_format_cast(nz, 2)
                        if not torch.equal(restored.cpu(), base.cpu()):
                            raise RuntimeError(f"NZ byte mismatch {key}")
                        del restored
                    param.data = nz.transpose(1, 2)
                    if "NZ" not in str(torch_npu.get_npu_format(param)) or param.shape != shape:
                        raise RuntimeError(f"NZ format mismatch {key}")
                    print(f"W1C {os.getpid()} {key} {id(param)} {mode} NZ", flush=True)
                    del base, nz
''')
emit("W1-D", "mxfp4.py", "            rows, dim = x.shape[0], x.shape[1] * dim\n", '''        elif x.shape in ((112, 16, 256), (336, 16, 256)) and x.dtype == torch.bfloat16:
            import os

            # A head contains eight complete MX groups. Preserve flat group order.
            if os.getenv("Q4_D_PACK4") == "1":
                rows, dim = rows // 4, dim * 4
''')
