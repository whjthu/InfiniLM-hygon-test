"""Verify the narrow V4 source delta and the original provider qualification."""
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
import os
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import render

with TemporaryDirectory() as folder:
    temp = Path(folder)
    for name, raw in render.members().items():
        (temp / name).write_bytes(raw)
    sys.path.insert(0, str(temp))
    import native_route as route
    sys.path.pop(0)


def instance(name, module, *bases):
    return type(name, bases or (object,), {"__module__": module})


HumanArgs = dataclass(instance("TrainingArguments", "transformers.training_args"))
HumanArgs.__dataclass_fields__["use_cpu"] = object()
HFSeq = instance("Seq2SeqTrainingArguments", "transformers.training_args_seq2seq", HumanArgs)
Mixin = instance("TrainArgumentsMixin", "swift.trainers.arguments")
SwiftSeq = instance("Seq2SeqTrainingArguments", "swift.trainers.arguments", Mixin, HFSeq)


class PosixFixture(PurePosixPath):
    def resolve(self, *, strict):
        assert strict
        return self


class Checks(unittest.TestCase):
    def test_original_real_terminal_and_provider_bound(self):
        pin, mro = render.historical()
        self.assertEqual(pin, route.CPU_ARGUMENT_SOURCE)
        self.assertEqual(mro, route.TRAINING_ARGS_MRO)
        self.assertEqual(pin[0], 141713)

    def test_loaded_path_declared_class_and_extent_must_match(self):
        path = str(route.TRAINING_ARGS_PATH).replace("\\", "/")
        loaded = SimpleNamespace(__file__=path, __spec__=SimpleNamespace(origin=path), TrainingArguments=HumanArgs)
        pin_events = []
        valid = SimpleNamespace(TrainingArguments=HumanArgs)
        with patch.object(route, "Path", PosixFixture), patch.object(route, "TRAINING_ARGS_PATH", PosixFixture(path)), \
             patch.object(os, "statvfs", return_value=SimpleNamespace(f_flag=1), create=True), \
             patch.object(os, "ST_RDONLY", 1, create=True):
            self.assertIs(route.bind_training_args(loaded, lambda *x: pin_events.append(x), valid, lambda _: path),
                          HumanArgs)
            self.assertEqual(pin_events[0][1:], route.CPU_ARGUMENT_SOURCE)
            with self.assertRaisesRegex(ValueError, "EFFECTIVE_TRAINING_ARGUMENTS_CLASS"):
                route.bind_training_args(loaded, lambda *_: None, SimpleNamespace(TrainingArguments=object), lambda _: path)
            loaded.__spec__.origin = "/wrong/training_args.py"
            with self.assertRaisesRegex(ValueError, "MODULE_ORIGIN"):
                route.bind_training_args(loaded, lambda *_: None, valid, lambda _: path)

    def test_same_spelling_is_not_same_imported_object(self):
        route.verify_parsed_training_args(SwiftSeq(), SimpleNamespace(TrainingArguments=HumanArgs))
        impostor = instance("TrainingArguments", "transformers.training_args")
        with self.assertRaisesRegex(ValueError, "MRO_OBJECT_IDENTITY"):
            route.verify_parsed_training_args(SwiftSeq(), SimpleNamespace(TrainingArguments=impostor))
        with self.assertRaisesRegex(ValueError, "MRO_OBJECT_IDENTITY"):
            route.verify_parsed_training_args(HFSeq(), SimpleNamespace(TrainingArguments=HumanArgs))

    def test_only_binding_members_change_and_original_denominator_stays(self):
        new = render.members()
        old = render.previous_members()
        self.assertEqual({name for name in new if new[name] != old[name]}, {"SOURCE_FILES.json", "native_route.py", "probe.py"})
        self.assertIn(b"N, WORLD, FIRST = 800, 8, 12", new["probe.py"])
        self.assertIn(b"runtime.run(args.output, 210, target=worker)", new["probe.py"])
        self.assertIn(render.REPLAY_BLOCK[0].encode(), new["probe.py"])
        self.assertNotIn(render.OLD_ROUTE_PIN.encode(), new["native_route.py"])


if __name__ == "__main__":
    unittest.main()
