"""The Molecular Discovery Agent: guardrails -> interpret -> plan -> bounded tool loop -> report.

Loop, in plain words:
  1. check the raw text (guardrails)
  2. interpret it into a plan (list of tool calls)
  3. for each planned call (at most `max_steps`, within a time budget):
       fill in values from earlier steps, validate the arguments, run the tool, validate the output,
       then LOOK at the result: stop if it failed, skip dependent steps if nothing valid came out,
       and retry once with a larger radius if neighborhood exploration found only known molecules
  4. build a structured, validated response (JSON) and a human-readable summary

No LLM, no API calls, no randomness except seeded sampling inside the tools.
"""
from __future__ import annotations

import time

from pydantic import ValidationError

from ..config import AGENT_TIME_BUDGET_S, MAX_AGENT_STEPS, MAX_PROPERTY_SMILES, MAX_RADIUS
from ..generate import MoleculeGenerator
from ..utils import MoleculeError, get_logger, is_transient, retry_with_backoff
from .guardrails import check_request_text
from .interpreter import SUPPORTED_TEXT, interpret
from .schemas import AgentResponse, GuardrailEvent, StepRecord, ToolCall
from .tools import ToolError, ToolRegistry, build_tools

log = get_logger()


def _format_validation_error(exc: ValidationError) -> str:
    return "; ".join(f"{'.'.join(str(p) for p in e['loc']) or 'input'}: {e['msg']}" for e in exc.errors())


class DiscoveryAgent:
    def __init__(self, generator: MoleculeGenerator, max_steps: int = MAX_AGENT_STEPS,
                 time_budget_s: float = AGENT_TIME_BUDGET_S, registry: ToolRegistry | None = None):
        self.generator = generator
        self.registry = registry or build_tools(generator)
        self.max_steps = max_steps
        self.time_budget_s = time_budget_s

    # ------------------------------------------------------------------ public
    def run(self, request: str) -> AgentResponse:
        t0 = time.perf_counter()
        text = request if isinstance(request, str) else ""

        verdict = check_request_text(request)
        if not verdict.ok:
            return self._reply("refused", text, [], [], [], verdict.message, t0,
                               guardrail=GuardrailEvent(code=verdict.code, message=verdict.message))

        plan = interpret(text)
        if not plan.intents:
            msg = self._out_of_scope_message(plan.unsupported_topics)
            return self._reply("out_of_scope", text, [], [], [], msg, t0)
        if plan.error_code and not plan.calls:
            return self._reply("rejected", text, plan.intents, [], [], plan.error_message or "", t0,
                               guardrail=GuardrailEvent(code=plan.error_code, message=plan.error_message or ""))

        warnings = list(plan.notes)
        queue = list(plan.calls)
        if plan.error_message:
            warnings.append(plan.error_message)
        if len(queue) > self.max_steps:
            warnings.append(f"The request needs {len(queue)} steps; only the first {self.max_steps} were run (step limit).")
            queue = queue[:self.max_steps]

        steps: list[StepRecord] = []
        truncated = len(plan.calls) > self.max_steps
        # "degraded" = we did less than was asked (unsupported part, truncated plan, skipped step)
        context: dict = {"generated": None, "retried": False, "degraded": bool(plan.unsupported_topics) or truncated or bool(plan.error_code)}
        failed = False
        while queue and len(steps) < self.max_steps:
            if time.perf_counter() - t0 > self.time_budget_s:
                warnings.append("Time budget exceeded; remaining steps were skipped.")
                context["degraded"] = True
                break
            call = queue.pop(0)
            args, skip_reason = self._resolve(call, context)
            if skip_reason:
                warnings.append(skip_reason)
                context["degraded"] = True
                continue
            record = self._execute(len(steps) + 1, call.tool, args)
            steps.append(record)
            if not record.ok:
                failed = True
                if queue:
                    warnings.append(f"{len(queue)} later step(s) were skipped because step {record.step} failed.")
                break
            self._inspect(record, queue, warnings, context)

        status = self._final_status(steps, failed, context["degraded"])
        summary = self._summarize(status, steps, warnings)
        return self._reply(status, text, plan.intents, plan.calls, steps, summary, t0, warnings=warnings)

    # ------------------------------------------------------------------ internals
    def _resolve(self, call: ToolCall, context: dict) -> tuple[dict, str | None]:
        """Fill in '$generated' from the previous generate step."""
        args = dict(call.args)
        if args.get("smiles") == "$generated":
            mols = context.get("generated")
            if not mols:
                return args, "No molecules were generated, so their properties were not calculated."
            if len(mols) > MAX_PROPERTY_SMILES:
                mols = mols[:MAX_PROPERTY_SMILES]
            args["smiles"] = mols
        return args, None

    def _execute(self, number: int, tool: str, args: dict) -> StepRecord:
        t0 = time.perf_counter()
        attempts = {"n": 0}
        try:
            validated = self.registry.validate_args(tool, args)
        except ValidationError as exc:
            return StepRecord(step=number, tool=tool, args=args, ok=False, error_code="validation_error",
                              error=_format_validation_error(exc), seconds=time.perf_counter() - t0)
        except ToolError as exc:
            return StepRecord(step=number, tool=tool, args=args, ok=False, error_code=exc.code, error=str(exc))

        def attempt():
            attempts["n"] += 1
            return self.registry.execute(tool, validated)

        try:
            output = retry_with_backoff(attempt, attempts=3, base_delay=0.2)  # only temporary errors are retried
            return StepRecord(step=number, tool=tool, args=args, ok=True, output=output, attempts=attempts["n"],
                              seconds=round(time.perf_counter() - t0, 4))
        except (MoleculeError, ToolError) as exc:
            code, msg = exc.code, str(exc)
        except Exception as exc:  # never crash the caller: report and move on
            log.exception("Tool %s failed", tool)
            code = "temporary_failure" if is_transient(exc) else "internal_error"
            msg = f"The tool failed unexpectedly ({type(exc).__name__}). Please try again."
        return StepRecord(step=number, tool=tool, args=args, ok=False, error_code=code, error=msg,
                          attempts=attempts["n"], seconds=round(time.perf_counter() - t0, 4))

    def _inspect(self, record: StepRecord, queue: list[ToolCall], warnings: list[str], context: dict) -> None:
        """Look at a finished step and decide what to do next."""
        if record.tool != "generate_molecules":
            return
        out = record.output
        mols = [m["smiles"] for m in out["molecules"]]
        context["generated"] = mols
        if out["n_valid"] == 0:
            warnings.append("The model produced no valid molecules for this request.")
            context["degraded"] = True
            return
        radius = record.args.get("radius", 0.5)
        if (out["method"] == "neighborhood" and out["n_novel"] == 0 and not context["retried"]
                and radius < MAX_RADIUS):
            new_radius = min(radius * 2, MAX_RADIUS)
            warnings.append(f"Every molecule found was already in QM9; retried once with radius {new_radius:g} instead of {radius:g}.")
            context["retried"] = True
            retry_args = {k: v for k, v in record.args.items() if k != "smiles"}
            retry_args["radius"] = new_radius
            queue.insert(0, ToolCall(tool="generate_molecules", args=retry_args))

    @staticmethod
    def _final_status(steps: list[StepRecord], failed: bool, degraded: bool) -> str:
        if failed:
            last = steps[-1]
            return "rejected" if last.error_code in ("validation_error", "missing_reference") else "error"
        if not steps:
            return "error"
        return "partial" if degraded else "ok"

    @staticmethod
    def _out_of_scope_message(topics: list[str]) -> str:
        if topics:
            return (f"I can't help with {', '.join(topics)}: this tool only explores small QM9-like molecules with a VAE. "
                    f"{SUPPORTED_TEXT}")
        return f"That is outside what I can do. {SUPPORTED_TEXT}"

    @staticmethod
    def _summarize(status: str, steps: list[StepRecord], warnings: list[str]) -> str:
        parts = []
        for s in steps:
            if not s.ok:
                parts.append(f"Step {s.step} ({s.tool}) failed [{s.error_code}]: {s.error}")
                continue
            o = s.output
            if s.tool == "generate_molecules":
                parts.append(f"Generated {o['n_unique']} unique valid molecules from {o['requested']} decoded points "
                             f"({o['method']}); {o['n_novel']} are not in the QM9 training set.")
            elif s.tool == "calculate_properties":
                parts.append(f"Computed RDKit properties for {len(o['records'])} molecule(s).")
            elif s.tool == "search_reference_molecules":
                top = o["hits"][0] if o["hits"] else None
                parts.append(f"Searched {o['n_searched']} QM9 training molecules; closest to {o['query_canonical']}: "
                             + (f"{top['smiles']} (Tanimoto {top['tanimoto']:.2f})." if top else "none."))
            elif s.tool == "analyze_latent_region":
                parts.append(f"Around {o['center_smiles']} (radius {o['radius']:g}): {o['n_unique']} unique molecules in "
                             f"{o['n_valid']} valid samples, {o['share_same_as_reconstruction']:.0%} identical to the center's "
                             f"reconstruction, {o['n_novel']} not in QM9.")
        return " ".join(parts) if parts else "Nothing was run."

    def _reply(self, status, request, intents, plan, steps, summary, t0, warnings=None, guardrail=None) -> AgentResponse:
        return AgentResponse(status=status, request=request[:2000], intents=list(intents), plan=list(plan), steps=steps,
                             summary=summary, warnings=warnings or [], guardrail=guardrail,
                             seconds=round(time.perf_counter() - t0, 4))
