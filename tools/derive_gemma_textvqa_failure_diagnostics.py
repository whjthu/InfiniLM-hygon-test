"""Derive a bounded error witness from the frozen Gemma TextVQA native caller."""

from hashlib import sha256


ORIGINAL = "b79997039c21ba1a9ce94bbf6ff5ef088aadeaa0bdd7deb425469dbfcf826afb"

WITNESS = r"""
def record_native_failure(summary, phase, exception=None, finish=None):
    import traceback

    by_phase = summary.setdefault("native_failure_phases", {})
    by_phase[phase] = by_phase.get(phase, 0) + 1
    if exception is None:
        finish = finish if finish in (None, "stop", "length", "eos", "finished", "cancelled") else "OTHER"
        sample = dict(phase=phase, finish=finish)
    else:
        # Record location without serializing exception text, input rows, or paths.
        trace = traceback.extract_tb(exception.__traceback__, limit=-5)
        roots = {"native.py", "transformers_engine.py", "infer_engine.py", "layer.py", "model.py",
                 "base.py", "contextlib.py", "gemma3.py", "modeling_gemma3.py"}
        frames = [(Path(row.filename).name, row.lineno) for row in trace if Path(row.filename).name in roots]
        code = "INFERENCE_TENSOR_WITHOUT_VERSION" if (
            isinstance(exception, RuntimeError) and str(exception) == "Inference tensors do not track version counter."
        ) else "UNCLASSIFIED"
        sample = dict(phase=phase, exception=type(exception).__name__, code=code, frames=frames)
    seen = summary.setdefault("native_failure_witnesses", [])
    if len(seen) < 8 and sample not in seen:
        seen.append(sample)
"""


def derive(original):
    if sha256(original).hexdigest() != ORIGINAL:
        raise ValueError("Frozen Gemma TextVQA native bytes differ")
    code = original.decode("utf8")
    changes = [
        ("def execute_native(", WITNESS + "\ndef execute_native("),
        ("    value_witness={}\n", "    value_witness={}\n    route_state = {'phase': 'engine_infer'}\n"),
        ("        options=kwargs['generation_config']\n",
         "        route_state['phase'] = 'template_route'\n        options=kwargs['generation_config']\n"),
        ("        with observe_lora(", "        route_state['phase'] = 'active_adapter_attestation'\n        with observe_lora("),
        ("            answer=delegate(*args,**kwargs)\n",
         "            route_state['phase'] = 'native_generate'\n            answer=delegate(*args,**kwargs)\n"),
        ("            activation.clear()\n", "            activation.clear()\n            route_state['phase'] = 'engine_infer'\n"),
        ("                if isinstance(answer,Exception):raise answer\n",
         "                if isinstance(answer,Exception):raise answer\n                route_state['phase'] = 'response'\n"),
        ("                elif choice.finish_reason!='stop':\n",
         "                elif choice.finish_reason!='stop':\n"
         "                    record_native_failure(summary,'non_stop_finish',finish=choice.finish_reason)\n"),
        ("            except Exception as error:\n",
         "            except Exception as error:\n                record_native_failure(summary,route_state['phase'],error)\n"),
        ("    except (OSError,ValueError,RuntimeError,TypeError,KeyError):\n",
         "    except (OSError,ValueError,RuntimeError,TypeError,KeyError) as error:\n"
         "        record_native_failure(summary,'model_setup_or_execution',error)\n"),
    ]
    for old, new in changes:
        if code.count(old) != 1:
            raise ValueError("Frozen Gemma error-boundary anchor differs")
        code = code.replace(old, new)
    compile(code, "native.py", "exec")
    return code.encode()
