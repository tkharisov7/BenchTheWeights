"""Run the frozen structural-repair baseline in an ordinary BenchTheWeights Harbor task."""
import hashlib
from pathlib import Path

from harbor.agents.base import BaseAgent


ARCHIVE = Path(__file__).resolve().parents[1] / "checkpoints/baseline/solver.pyz"
SHA256 = "47bb28e5e6175480cc89a7f1aaf809f8fd5b1421613e41d919c4c48d7455bca8"


class DirectRepairAgent(BaseAgent):
    def __init__(self, *args, seed=1, **kwargs):
        super().__init__(*args, **kwargs)
        self.seed = int(seed)
        if self.seed < 0:
            raise ValueError("The solver seed must be nonnegative")

    @staticmethod
    def name():
        return "zo-baseline-direct"

    def version(self):
        return SHA256

    async def setup(self, environment):
        if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != SHA256:
            raise ValueError("Frozen baseline archive checksum mismatch")
        await environment.upload_file(ARCHIVE, "/work/zo-baseline.pyz")

    async def run(self, instruction, environment, context):
        # The archive's default entry point selects a different research method.
        result = await environment.exec(
            'PYTHONPATH="zo-baseline.pyz:$PYTHONPATH" python3 -m solve '
            f'--mode direct --seed {self.seed} --max-passes 50',
            cwd="/work",
        )
        if result.return_code:
            raise RuntimeError(f"Direct repair exited with {result.return_code}: {result.stderr or result.stdout}")
