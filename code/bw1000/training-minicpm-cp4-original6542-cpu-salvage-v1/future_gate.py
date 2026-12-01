"""The bounded CP4 completion gate, isolated from the executed worker."""
import ast
from hashlib import sha256


ORIGINAL = "fbf05ae62303b40883c7ac459e9871ddb154d7aa40c4784e25a807ee561ed7c7"
LEGACY = "if arm=='resumed':row['complete']=row['complete'] and value['native_resume_window_complete'] is True"
BOUNDED = ("if arm=='resumed':row['complete']=row['complete'] and "
           "value['native_resume_window_complete'] is False and value['diagnostic_stop_step']==4 "
           "and value['diagnostic_stop_requested'] is True and value['declared_observation_window_complete'] is True")


def rank_metadata_only(raw):
    if sha256(raw).hexdigest() != ORIGINAL:
        raise ValueError("EXACT_ORIGINAL_6542_TARGET_WORKER")
    source = raw.decode()
    node, = (item for item in ast.parse(source).body
             if isinstance(item, ast.FunctionDef) and item.name == "rank_metadata")
    start, finish = node.lineno - 1, node.end_lineno
    code = "".join(source.splitlines(keepends=True)[start:finish])
    if code.count(LEGACY) != 1 or "steps==[4]" not in code or "expected=4" not in code:
        raise ValueError("EXACT_BOUNDED_CP4_RANK_METADATA_ANCHORS")
    fixed = code.replace(LEGACY, BOUNDED, 1)
    compile(fixed, "<review-only step4 rank metadata>", "exec")
    return fixed


def bounded_result(value, rank):
    return (value["rank"] == rank and value["world_size"] == 8
            and value["completed_global_step"] == 4
            and value["diagnostic_stop_step"] == 4 and value["diagnostic_stop_requested"] is True
            and value["declared_observation_window_complete"] is True
            and value["native_resume_window_complete"] is False
            and [row["global_step"] for row in value["steps"]] == [4]
            and value["saved_checkpoints"] == [4] and len(value["inputs"]) == len(value["outputs"]) == 4)
