"""Run KernelBlaster's RL optimizer against the shared SM80 GEMM evaluator."""

import asyncio
import random
import re
import shutil
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.path[:0] = [str(ROOT.parent.parent), str(ROOT / "src")]

from harness.evaluate import SEED
from harness.run import CONTRACT, DRIVER, PROBE, STARTER, main


def probe(model):
    from kernelblaster.agents.utils.query import generate_code, set_text_backend

    with set_text_backend(model):
        response = asyncio.run(generate_code(
            [{"role": "user", "content": PROBE}], model=model.profile.model,
        ))
    return response.response


async def optimize(run):
    from loguru import logger
    from kernelblaster.agents.database import get_elapsed_cycles_v2
    from kernelblaster.agents.opt_ncu_rl import RLNCUAgent, FeedbackConfig
    from kernelblaster.config import GPUType
    from kernelblaster.agents.utils import FeedbackError, set_text_backend

    def text_backend(messages):
        signature = "gemm(const half*, const half*, half*, int, cudaStream_t)"
        amended = [
            {**item, "content": re.sub(
                r"launch_gpu_implementation(?:\(void\*, void\*, void\*, int64_t\))?",
                signature, item["content"],
            )}
            for item in messages
        ]
        context = (
            f"{CONTRACT}\nRecent shared evaluator results:\n{run.history()}\n"
            "Choose distinct SM80 tactics. Aggregate latency matters across all tuning sizes. "
            "Keep all CUDA kernel code together in a single cpp block when asked for source."
        )
        return run.model([{"role": "system", "content": context}, *amended])

    class Agent(RLNCUAgent):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.results = {STARTER.read_text(): run.baseline}

        async def gather_perf_metrics(self, path):
            code = path.read_text()
            if re.search(r"_attempt\d+\.cu$", path.name):
                if not run.remaining:
                    raise FeedbackError("Candidate budget exhausted")
                data, result = run.submit(code, f"RL {path.stem}")
                if not result["passed"]:
                    raise FeedbackError(f"{result['reason']}\n{result['diagnostics']}")
                self.results[code] = data
            else:
                data = self.results[code]
            profile = data["profile"]
            log = "\n".join(
                [f"Elapsed Cycles: {profile['elapsed_cycles']}"] +
                [f"{kernel['kernel']}: {kernel['cycles']} cycles, "
                 f"{kernel['tensor_instructions']} Tensor Core instructions"
                 for kernel in profile["kernels"]]
            )
            return code, log, profile, get_elapsed_cycles_v2(log)

    random.seed(SEED)
    db = run.directory / "experience"
    db.mkdir()
    seeds = ROOT / "data" / "kernelblaster"
    for path in seeds.glob("optimization_database*"):
        shutil.copyfile(path, db / path.name)

    config = FeedbackConfig(
        agent_name="rl", base_folder=run.directory, logger=logger,
        init_user_prompt=CONTRACT, model=run.model.profile.model, gpu=GPUType.A100,
        test_code_fp=DRIVER,
    )
    with set_text_backend(text_backend):
        agent = Agent(config, STARTER, db / "optimization_database.md",
                      max_rollout_steps=1, update_frequency=3)
        await agent.initialize()
        state = await agent.database.get_state_from_ncu_report(
            agent.last_ncu_log, {}, agent.code_to_optimize, elapsed_cycles=agent.initial_cycles,
        )
        while run.remaining:
            prior = len(run.records)
            trajectory = await agent.run_rollout(agent.code_to_optimize, state)
            agent.replay_buffer.add_trajectory(trajectory)
            agent.iteration_count += 1
            if len(run.records) == prior:
                run.failure("RL rollout did not produce an evaluable candidate; see model and RL logs")
            if agent.iteration_count % agent.update_frequency == 0:
                await agent.policy_update_cycle()
        agent.database._persist_database()


def tune(run):
    asyncio.run(optimize(run))


if __name__ == "__main__":
    sys.exit(main(only_agent="kernelblaster"))
