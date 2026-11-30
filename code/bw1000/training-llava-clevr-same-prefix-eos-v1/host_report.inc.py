    from math import isfinite

    folder = work / "eval/once"
    if not (folder / "result.json").is_file():
        return result
    raw = read(folder / "result.json", limit=64 << 10)
    parsed = json.loads(raw)
    need(parsed["request"] == request and parsed["planned"] == 2
         and parsed["optimizer_updates"] == parsed["heldout_rows"] == 0
         and parsed["historical_prompt_equality_established"] is False
         and parsed["supervised_mask_authorized"] is False
         and type(parsed["generation_calls"]) is int and 0 <= parsed["generation_calls"] <= 2,
         "EXACT_SAME_PREFIX_RESULT_IDENTITY")
    if roles["gpu"] is not None:
        need(parsed["step"] == roles["gpu"][0], "EXACT_SAME_PREFIX_GPU_IDENTITY")
    cells = {}
    pins = parsed["cells_SHA256"]
    need(len(pins) == parsed["observed"] == 2 - parsed["missing"], "EXACT_ORIGINAL_TWO_ARM_DENOMINATOR")
    for name, pin in pins.items():
        match = re.fullmatch(r"(base|cp25)-([0-9]{2})\.json", name)
        need(match is not None and HEX.fullmatch(pin) is not None, "EXACT_TWO_ARM_CELL_PATH")
        arm, ordinal = match[1], int(match[2])
        cell = json.loads(read(folder / name, pin, 4096))
        need(1 <= ordinal <= 64 and arm not in cells and (cell["arm"], cell["ordinal"]) == (arm, ordinal)
             and cell["image_SHA256"] == "e0e9e1c96951283e0ce9db9bf220499301a6d7b147dd1221793157b8b8f0912b"
             and HEX.fullmatch(cell["reference_prefix_SHA256"]) is not None and cell["target_unforced"] is True
             and 0 < cell["forced_caption_tokens"] < 128 and cell["answer_prefix_tokens"] == 227
             and cell["native_cache_iterations"] == cell["forced_caption_tokens"] + 1
             and cell["native_generate_calls"] == 1
             and type(cell["actual_selected_eos"]) is type(cell["raw_argmax_matches_actual_selected"]) is bool
             and type(cell["full_vocab_values_equal"]) is type(cell["argmax_equal"]) is bool
             and isfinite(cell["max_absolute_logit_difference"]) and cell["max_absolute_logit_difference"] >= 0
             and cell["full_vocab_values_equal"] == (cell["max_absolute_logit_difference"] == 0)
             and (not cell["full_vocab_values_equal"] or cell["argmax_equal"]),
             "EXACT_FINITE_UNFORCED_EOS_CELL")
        expected = "EXACT_EQUAL" if cell["full_vocab_values_equal"] else "SAME_ARGMAX" if cell["argmax_equal"] else "ARGMAX_DIFFERS"
        need(cell["disposition"] == expected, "EXACT_SAME_PREFIX_CELL_DISPOSITION")
        for view in ("teacher_forced", "incremental_raw"):
            row = cell[view]
            need(type(row["eos_rank_lower"]) is type(row["eos_rank_upper"]) is int
                 and 1 <= row["eos_rank_lower"] <= row["eos_rank_upper"] <= 151936
                 and type(row["eos_is_argmax"]) is bool and (not row["eos_is_argmax"] or row["eos_rank_lower"] == 1)
                 and isfinite(row["eos_log_probability"]) and row["eos_log_probability"] <= 0,
                 "EXACT_NATIVE_EOS_RANK_AND_LIKELIHOOD")
        cells[arm] = cell
    pair = len(cells) == 2
    if pair:
        need(all(cells["base"][key] == cells["cp25"][key] for key in ("ordinal", "reference_prefix_SHA256",
                 "answer_prefix_tokens", "forced_caption_tokens")), "EXACT_TWO_ARM_SOURCE_AND_PREFIX")
    native = parsed["native_verification"]
    counters = dict(step=roles["gpu"][0] if roles["gpu"] else None, model_loads=1, actual_forward_calls=2,
                    actual_generate_calls=2, adapter_tensors_verified=504, paired_native_inputs=1)
    predicates = (native.get("base_diagnostic") or {}).get("predicates") or {}
    result.update(sealed=True, seal_SHA256=sha256(raw).hexdigest(), observed=len(cells),
                  missing=parsed["missing"], native_verification=native, paired_metrics=cells,
                  supervised_mask_authorized=False, worker_failure=parsed["failure"])
    result["diagnostic_GO"] = (result["cleanup_verified"] and gpu is not None and gpu[2:4] == ["COMPLETED", "0:0"]
                               and parsed["completed"] is True and pair
                               and {key: native.get(key) for key in counters} == counters
                               and bool(predicates) and all(value is True for value in predicates.values()))
    return result
