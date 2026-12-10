"""Exercise the zipapp handoff and avoid treating missing telemetry as failure."""

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from home_scratch import configure_home_scratch
from zipfile import ZipFile

import btw42_behavior as behavior


with TemporaryDirectory(dir=configure_home_scratch()) as tmp:
    root=Path(tmp)
    parent,wrapped,disabled=(root/f"{name}.pyz" for name in ("parent","wrapped","disabled"))
    alias,feature=behavior.contract("a"*64,"round-00228")
    startup=b"from original import solve\nsolve()\n"
    solver=b"import sys\ndef solve(): print(sys.argv[1:])\n"
    with ZipFile(parent,"w") as z:
        z.writestr("__main__.py",startup)
        z.writestr("original.py",solver)
    for path, enabled in ((wrapped,True),(disabled,False)):
        entry=behavior.entry(alias,feature)
        with ZipFile(path,"w") as z:
            z.writestr("__main__.py",entry if enabled else entry.replace(b"FEATURE_ENABLED = True",b"FEATURE_ENABLED = False"))
            z.writestr(alias+".py",startup)
            z.writestr("original.py",solver)
            z.writestr(feature+".py",b"def main(fallback): raise RuntimeError('must stay off')\n")
    behavior.verify_parent(parent,wrapped,alias,feature)
    args=["--method","moment","--seed","1"]
    assert subprocess.check_output([sys.executable,parent,*args])==subprocess.check_output([sys.executable,disabled,*args])
    with ZipFile(wrapped,"w") as z:
        z.writestr("__main__.py",behavior.entry(alias,feature))
        z.writestr(alias+".py",startup)
        z.writestr("original.py",b"# swapped out")
    try:
        behavior.verify_parent(parent,wrapped,alias,feature)
    except ValueError as exc:
        assert "incumbent module changed" in str(exc)
    else:
        raise AssertionError("Unexpected fallback bytes accepted")
    trajectory=root/"killreal_trajectory.jsonl"
    trajectory.write_text('false\n{"event":"coverage_summary","locked_confirmed":false}\n')
    record=dict(method="moment",forward_passes=49,development_holdout=dict(signed_patch_sha256="abcd", before=0, after=0))
    trace=behavior.episode({},record,trajectory,{})
    assert trace["hypothesis_tested"] is None and trace["confirmed"] is False and trace["final_edit_sha256"]=="abcd"
    trace=behavior.episode({},record,trajectory,{"proposed":True,"screened":False})
    assert trace["hypothesis_tested"] is False
