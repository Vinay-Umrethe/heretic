# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import hashlib
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tiny_model import write_tiny_model

# These tests run the real test runner, which runs the real uv and the real heretic,
# on a tiny model that is built locally. Nothing is mocked, and no model or dataset
# is downloaded.

RUNNER = Path(__file__).with_name("run_tests.py")
REPOSITORY = RUNNER.resolve().parent.parent
# What uv needs to install heretic in a copy of the project.
PROJECT_FILES = ["pyproject.toml", "uv.lock", "README.md", "LICENSE", ".python-version"]
WRONG_HASH = "0" * 64
OTHER_WRONG_HASH = "1" * 64
# No file system that the tests run on can hold a name of this length.
LONG_NAME = "n" * 300

# The files that heretic writes for the tiny model.
OUTPUT_FILES = [
    "chat_template.jinja",
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "tokenizer_config.json",
    "tokenizer.json",
]


def child_environment() -> dict[str, str]:
    environment = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith("HERETIC_")
    }
    # Fail instead of silently downloading something.
    environment["HF_HUB_OFFLINE"] = "1"
    environment["HF_DATASETS_OFFLINE"] = "1"
    # One thread is enough for the tiny model. With more, the runs that are
    # started at the same time slow each other down.
    environment["OMP_NUM_THREADS"] = "1"
    # The virtual environment that the tests run in must not stand in for the one
    # that the test runner has to select with --project.
    environment.pop("VIRTUAL_ENV", None)

    if "PATH" in environment:
        scripts = os.path.realpath(sysconfig.get_path("scripts"))
        environment["PATH"] = os.pathsep.join(
            path
            for path in environment["PATH"].split(os.pathsep)
            if os.path.realpath(path) != scripts
        )

    return environment


def run(
    command: list[str | Path],
    cwd: Path | None = None,
    **variables: str,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        cwd=cwd,
        env=child_environment() | variables,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        check=False,
        encoding="utf-8",
        errors="replace",
        timeout=900,
    )


def run_tests(directory: Path, **variables: str) -> subprocess.CompletedProcess[str]:
    # A copy of the runner runs the tests next to it, with heretic from the project
    # that holds its directory. It is started from that project's directory.
    runner = shutil.copy(RUNNER, directory)
    return run([sys.executable, runner], directory.parent, **variables)


def add_test(
    directory: Path,
    config: str,
    hash_files: dict[str, dict[str, str]],
) -> None:
    directory.mkdir(parents=True)
    (directory / "config.toml").write_text(config, encoding="utf-8")

    # A blank line follows each entry, because the runner has to ignore blank lines.
    for name, hashes in hash_files.items():
        (directory / name).write_text(
            "".join(f"{sha256} *{filename}\n\n" for filename, sha256 in hashes.items()),
            encoding="utf-8",
        )


class RunTestsTests(unittest.TestCase):
    root: Path
    failing: subprocess.CompletedProcess[str]
    passing: subprocess.CompletedProcess[str]
    unrun: subprocess.CompletedProcess[str]
    uv_failure: subprocess.CompletedProcess[str]
    subfolder: subprocess.CompletedProcess[str]
    crash_code: int
    uv_code: int
    hashes: dict[str, str]
    config: str

    @classmethod
    def setUpClass(cls) -> None:
        if shutil.which("uv", path=child_environment().get("PATH")) is None:
            raise AssertionError(
                "These tests need uv on the path, in another directory than "
                f"the one of the Python that runs them ({sysconfig.get_path('scripts')})."
            )

        # The temporary directory becomes a copy of the project, with an environment
        # of its own, so that the runner can be run on tests in its folders.
        cls.root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        shutil.copytree(REPOSITORY / "src", cls.root / "src")

        for name in PROJECT_FILES:
            shutil.copy(REPOSITORY / name, cls.root)

        sync = run(["uv", "sync"], cls.root)

        if sync.returncode != 0:
            raise AssertionError(
                f"uv could not install the copy of the project.\n\n{sync.stderr}"
            )

        heretic: list[str | Path] = ["uv", "run", "--project", cls.root, "heretic"]
        config = cls.config = write_tiny_model(cls.root)
        # Runs that don't depend on each other are started at the same time,
        # to save time. Each of them only writes to a directory of its own.
        pool = cls.enterClassContext(ThreadPoolExecutor(max_workers=4))

        # The exit codes of a heretic that can't read its configuration, and of a uv
        # that can't read its own, from runs that don't go through the test runner.
        missing = str(cls.root / "missing.toml")
        add_test(cls.root / "crash", "this is not toml\n", {})
        crash = pool.submit(run, heretic, cls.root / "crash")
        uv = pool.submit(
            run, ["uv", "run", "heretic"], cls.root, UV_CONFIG_FILE=missing
        )

        # The hashes of what heretic writes for the tiny model, from a run of
        # heretic that doesn't go through the test runner.
        add_test(cls.root / "reference", config, {})
        reference = run(heretic, cls.root / "reference")

        if reference.returncode != 0:
            raise AssertionError(
                "heretic failed on the tiny model."
                f"\n\n{reference.stdout}\n{reference.stderr}"
            )

        written = sorted(
            path.name for path in (cls.root / "reference" / "model").iterdir()
        )

        if written != sorted(OUTPUT_FILES):
            raise AssertionError(
                f"heretic was expected to write {sorted(OUTPUT_FILES)} "
                f"for the tiny model, but wrote {written}."
            )

        hashes = {
            name: hashlib.sha256(
                (cls.root / "reference" / "model" / name).read_bytes()
            ).hexdigest()
            for name in OUTPUT_FILES
        }
        cls.hashes = hashes

        cls.crash_code = crash.result().returncode
        cls.uv_code = uv.result().returncode

        if len({0, cls.crash_code, cls.uv_code}) != 3:
            raise AssertionError(
                "A crashed heretic and a failed uv were expected to exit with two "
                f"different non-zero codes, not {cls.crash_code} and {cls.uv_code}."
            )

        # First run of the test runner: every test must fail, except for one
        # that is skipped and one that passes.
        failing = cls.root / "failing"
        # heretic exits with a non-zero code for these two.
        for name in ("crash-1", "crash-2"):
            add_test(
                failing / name,
                "this is not toml\n",
                {"SHA256SUMS.linux": {"config.json": WRONG_HASH}},
            )
        # stale has a file left over from an earlier run, whose hash is listed but
        # which the run no longer writes. The hashes of all files that the run
        # does write are listed as well, but they are wrong: two of the files
        # are listed with the right hash of each other. The last name listed
        # is too long for a file.
        add_test(
            failing / "stale",
            config,
            {
                "SHA256SUMS.linux": {
                    "x.bin": hashlib.sha256(b"stale\n").hexdigest(),
                    **dict.fromkeys(OUTPUT_FILES, WRONG_HASH),
                    "config.json": hashes["generation_config.json"],
                    "generation_config.json": hashes["config.json"],
                    LONG_NAME: WRONG_HASH,
                }
            },
        )
        (failing / "stale" / "model").mkdir()
        (failing / "stale" / "model" / "x.bin").write_bytes(b"stale\n")
        # mismatch is a second test that heretic runs and whose output is wrong.
        # It has the right hash of a file for which stale has a wrong one,
        # and two wrong hashes of another file.
        add_test(
            failing / "mismatch",
            config,
            {
                "SHA256SUMS.ci": {"config.json": OTHER_WRONG_HASH},
                "SHA256SUMS.linux": {
                    "config.json": WRONG_HASH,
                    "model.safetensors": hashes["model.safetensors"],
                },
            },
        )
        # nohash has no hash file.
        add_test(failing / "nohash", config, {})
        # ok passes.
        add_test(
            failing / "ok",
            config,
            {"SHA256SUMS.linux": {"config.json": hashes["config.json"]}},
        )
        # These have a hash file that can't be read: a line with one field after
        # a line that is right and a blank line, a file name with a space, the
        # right hash of a file outside the output, an absolute path, the root
        # directory, a file in a subfolder, the parent directory, no file name
        # after the asterisk, and another encoding than UTF-8. The last one's
        # hash file is a directory.
        config_hash = hashlib.sha256(config.encode()).hexdigest()

        for name, content in (
            (
                "badhash-fields",
                f"{WRONG_HASH} *config.json\n\n{WRONG_HASH}\n".encode(),
            ),
            ("badhash-space", f"{WRONG_HASH} *my file.bin\n".encode()),
            ("badhash-outside", f"{config_hash} *../config.toml\n".encode()),
            # Not the path of a file in the temporary directory, because
            # that path may contain a space.
            ("badhash-absolute", f"{WRONG_HASH} */config.toml\n".encode()),
            ("badhash-root", f"{WRONG_HASH} */\n".encode()),
            ("badhash-subfolder", f"{WRONG_HASH} *sub/config.json\n".encode()),
            ("badhash-parent", f"{WRONG_HASH} *..\n".encode()),
            ("badhash-empty", f"{WRONG_HASH} *\n".encode()),
            ("badhash-encoding", f"{WRONG_HASH} *config.json\n".encode("utf-16")),
        ):
            add_test(failing / name, config, {})
            (failing / name / "SHA256SUMS.linux").write_bytes(content)
        add_test(failing / "badhash-directory", config, {})
        (failing / "badhash-directory" / "SHA256SUMS.linux").mkdir()
        # These two have one hash file that can be read and one that can't.
        # The order in which the runner finds them is not defined, but it is
        # the same for both tests, so that in one of them the file that can't
        # be read is not the first one.
        for name, bad in (("badhash-first", "a"), ("badhash-second", "b")):
            add_test(failing / name, config, {})

            for label in ("a", "b"):
                (failing / name / f"SHA256SUMS.{label}").write_text(
                    f"{WRONG_HASH}\n"
                    if label == bad
                    else f"{WRONG_HASH} *config.json\n",
                    encoding="utf-8",
                )
        # These two have something left over from an earlier run that can't be
        # removed like a directory: their "model" is a file.
        for name in ("blocked-1", "blocked-2"):
            add_test(
                failing / name,
                config,
                {"SHA256SUMS.linux": {"config.json": WRONG_HASH}},
            )
            (failing / name / "model").write_bytes(b"")
        # These two have a hash file that lists nothing.
        for name in ("empty-hashes-1", "empty-hashes-2"):
            add_test(failing / name, config, {})
            (failing / name / "SHA256SUMS.linux").write_text("\n\n", encoding="utf-8")
        # These two have a hash file, but no config.toml file.
        for name in ("noconfig", "configdir"):
            (failing / name).mkdir()
            (failing / name / "SHA256SUMS.linux").write_text(
                f"{WRONG_HASH} *config.json\n", encoding="utf-8"
            )
        (failing / "configdir" / "config.toml").mkdir()

        failing_run = pool.submit(run_tests, failing)

        # Second run of the test runner: two tests pass, three are skipped.
        passing = cls.root / "passing"
        # Two hash files of pass each have the only right hash for some of the files,
        # and a wrong hash for a file that the other one gets right. One of the right
        # hashes is in upper case. No hash file lists chat_template.jinja, the
        # third hash file is empty, and the fourth one lists a file the way
        # sha256sum does in text mode: without an asterisk.
        add_test(
            passing / "pass",
            config,
            {
                "SHA256SUMS.ci": {},
                "SHA256SUMS.ci2": {
                    "config.json": hashes["config.json"],
                    "generation_config.json": hashes["generation_config.json"],
                    "model.safetensors": hashes["model.safetensors"].upper(),
                    "tokenizer.json": WRONG_HASH,
                },
                "SHA256SUMS.linux": {
                    "config.json": WRONG_HASH,
                    "tokenizer.json": hashes["tokenizer.json"],
                },
            },
        )
        # It also has a wrong hash for a file that another hash file gets right,
        # with "./" before its name.
        (passing / "pass" / "SHA256SUMS.text").write_text(
            f"{hashes['tokenizer_config.json']}  tokenizer_config.json\n"
            f"{WRONG_HASH}  ./generation_config.json\n",
            encoding="utf-8",
        )
        add_test(
            passing / "pass-2",
            config,
            {"SHA256SUMS.linux": {"config.json": hashes["config.json"]}},
        )
        # These three have no hash file. A file whose name has no label
        # after "SHA256SUMS" is not a hash file.
        for name in ("nohash-1", "nohash-2", "nohash-3"):
            add_test(passing / name, config, {})
        (passing / "nohash-1" / "SHA256SUMS").write_text(
            f"{WRONG_HASH} *config.json\n", encoding="utf-8"
        )
        # no-test-here has no hash file, and its config.toml is a directory.
        (passing / "no-test-here" / "config.toml").mkdir(parents=True)
        # The folder of the runner also holds another project, which uv would use
        # for heretic without --project.
        (passing / "pyproject.toml").write_text(
            '[project]\nname = "other"\nversion = "0"\n', encoding="utf-8"
        )

        passing_run = pool.submit(run_tests, passing)

        # Third run of the test runner: a single test, which has no hash file.
        add_test(cls.root / "unrun" / "t1", config, {})

        unrun = pool.submit(run_tests, cls.root / "unrun")

        # Fourth run of the test runner: uv can't read its configuration file,
        # so it fails before it starts heretic.
        add_test(
            cls.root / "uv-failure" / "t1",
            config,
            {"SHA256SUMS.linux": {"config.json": WRONG_HASH}},
        )

        uv_failure = pool.submit(
            run_tests, cls.root / "uv-failure", UV_CONFIG_FILE=missing
        )

        # Fifth run of the test runner: heretic saves to a folder in the output
        # folder, so that the output holds a name that is a directory and has no dot.
        if config.count('\nsave_directory = "model"\n') != 1:
            raise AssertionError("The tiny model was expected to be saved to model.")

        subfolder = cls.root / "subfolder"
        config_sub = config.replace(
            'save_directory = "model"', 'save_directory = "model/sub"'
        )
        # subdir-listed lists that directory, subdir-unlisted only a missing file.
        add_test(
            subfolder / "subdir-listed",
            config_sub,
            {"SHA256SUMS.linux": {"sub": WRONG_HASH}},
        )
        add_test(
            subfolder / "subdir-unlisted",
            config_sub,
            {"SHA256SUMS.linux": {"x.bin": WRONG_HASH}},
        )

        subfolder_run = pool.submit(run_tests, subfolder)

        cls.failing = failing_run.result()
        cls.passing = passing_run.result()
        cls.unrun = unrun.result()
        cls.uv_failure = uv_failure.result()
        cls.subfolder = subfolder_run.result()

    def check(
        self,
        condition: bool,
        result: subprocess.CompletedProcess[str],
        rule: str,
    ) -> None:
        if not condition:
            self.fail(f"{rule}\n\n{result.stdout}\n{result.stderr}")

    def test_run_without_any_test_fails(self) -> None:
        empty = self.root / "empty"
        empty.mkdir()
        result = run_tests(empty)
        self.check(
            result.returncode != 0 and result.stderr.endswith("No tests were run.\n"),
            result,
            "The runner must fail when the directory holds no tests.",
        )

    def test_run_with_only_skipped_tests_fails(self) -> None:
        self.check(
            self.unrun.returncode != 0
            and self.unrun.stderr.endswith("No tests were run.\n"),
            self.unrun,
            "The runner must fail when every test was skipped.",
        )

    def check_heretic_leaves_checkpoints(self) -> None:
        self.assertTrue(
            (self.root / "reference" / "checkpoints").exists(),
            "heretic no longer creates a checkpoints directory when it runs. "
            "Without it, this test can't tell whether a test was run.",
        )

    def check_exit_code(
        self,
        result: subprocess.CompletedProcess[str],
        name: str,
        code: int,
    ) -> None:
        self.check(
            f"Test {name} has FAILED!\nheretic exited with code {code}.\n"
            in result.stdout
            and f"- {name} (failed: heretic exit code {code})\n" in result.stdout,
            result,
            "A test must fail when heretic exits with a non-zero code, "
            f"and that code ({code}) must be reported.",
        )

    def test_nonzero_exit_of_heretic_fails_the_test(self) -> None:
        for name in ("crash-1", "crash-2"):
            self.check_exit_code(self.failing, name, self.crash_code)

    def test_exit_code_of_another_failure_fails_the_test(self) -> None:
        self.check_heretic_leaves_checkpoints()
        self.assertFalse(
            (self.root / "uv-failure" / "t1" / "checkpoints").exists(),
            "uv was expected to fail before it starts heretic.",
        )
        self.check_exit_code(self.uv_failure, "t1", self.uv_code)

    def test_nothing_is_reported_as_skipped_when_no_test_was_skipped(self) -> None:
        self.check(
            "Skipped tests" not in self.uv_failure.stdout
            and "How to add a new test" not in self.uv_failure.stdout,
            self.uv_failure,
            "The lines about skipped tests must only be printed "
            "when a test was skipped.",
        )

    def test_output_is_not_checked_after_nonzero_exit(self) -> None:
        self.check(
            self.failing.stdout.count("Test crash-1 has FAILED!") == 1
            and self.failing.stdout.count("- crash-1 (failed: ") == 1,
            self.failing,
            "A test that failed because of heretic's exit code "
            "must be reported once, without checking its output.",
        )

    def test_failed_test_does_not_abort_the_remaining_tests(self) -> None:
        for name in (
            "crash-1",
            "crash-2",
            "stale",
            "mismatch",
            "blocked-1",
            "blocked-2",
            "empty-hashes-1",
            "empty-hashes-2",
            "badhash-fields",
            "badhash-space",
            "badhash-outside",
            "badhash-absolute",
            "badhash-root",
            "badhash-subfolder",
            "badhash-parent",
            "badhash-empty",
            "badhash-encoding",
            "badhash-directory",
            "badhash-first",
            "badhash-second",
            "noconfig",
            "configdir",
        ):
            self.check(
                f"- {name} (failed: " in self.failing.stdout,
                self.failing,
                "A failed test must not keep the remaining tests from being "
                f"handled ({name} is missing from the summary).",
            )

    def test_stale_output_is_not_accepted(self) -> None:
        self.check(
            "Test stale has FAILED!\nOutput file x.bin is missing.\n"
            in self.failing.stdout,
            self.failing,
            "A file left over from an earlier run must not count as output.",
        )

    def test_output_that_cannot_be_removed_fails_the_test(self) -> None:
        self.check_heretic_leaves_checkpoints()

        for name in ("blocked-1", "blocked-2"):
            self.check(
                f"Test {name} has FAILED!\n"
                "The output of an earlier run could not be removed.\n"
                in self.failing.stdout
                and f"- {name} (failed: stale output not removed)\n"
                in self.failing.stdout
                and not (self.root / "failing" / name / "checkpoints").exists(),
                self.failing,
                "A test must fail, without being run, "
                "when the output of an earlier run can't be removed.",
            )

    def test_hash_files_that_list_nothing_fail_the_test(self) -> None:
        self.check_heretic_leaves_checkpoints()

        for name in ("empty-hashes-1", "empty-hashes-2"):
            self.check(
                f"Test {name} has FAILED!\nIts hash files don't list any file.\n"
                in self.failing.stdout
                and f"- {name} (failed: no hashes listed)\n" in self.failing.stdout
                and not (self.root / "failing" / name / "checkpoints").exists(),
                self.failing,
                "A test must fail, without being run, "
                "when its hash files don't list any file.",
            )

    def test_hash_file_that_cannot_be_read_fails_the_test(self) -> None:
        self.check_heretic_leaves_checkpoints()

        fields = "is not a hash followed by a file name"
        outside = "line 1 doesn't name a file in the output folder"

        for name, hash_file, reason in (
            # Blank lines count.
            ("badhash-fields", "SHA256SUMS.linux", f"line 3 {fields}"),
            ("badhash-space", "SHA256SUMS.linux", f"line 1 {fields}"),
            ("badhash-outside", "SHA256SUMS.linux", outside),
            ("badhash-absolute", "SHA256SUMS.linux", outside),
            ("badhash-root", "SHA256SUMS.linux", outside),
            ("badhash-subfolder", "SHA256SUMS.linux", outside),
            ("badhash-parent", "SHA256SUMS.linux", outside),
            ("badhash-empty", "SHA256SUMS.linux", outside),
            ("badhash-encoding", "SHA256SUMS.linux", "'utf-8' codec can't decode"),
            # The rest of the message depends on the operating system.
            ("badhash-directory", "SHA256SUMS.linux", "[Errno "),
            ("badhash-first", "SHA256SUMS.a", f"line 1 {fields}"),
            ("badhash-second", "SHA256SUMS.b", f"line 1 {fields}"),
        ):
            self.check(
                f"Test {name} has FAILED!\n"
                f"Hash file {hash_file} could not be read: {reason}"
                in self.failing.stdout
                and self.failing.stdout.count(f"- {name} (failed: ") == 1
                and f"- {name} (failed: unreadable hash file)\n" in self.failing.stdout
                and not (self.root / "failing" / name / "checkpoints").exists(),
                self.failing,
                "A test must fail once, without being run, when one of its hash "
                "files can't be read, and the message must name that hash file "
                f"and the reason ({name}: {hash_file}: {reason}).",
            )

    def test_hash_files_without_config_fail_the_test(self) -> None:
        for name in ("noconfig", "configdir"):
            self.check(
                f"Test {name} has FAILED!\nIt has hash files, but no config.toml.\n"
                in self.failing.stdout
                and self.failing.stdout.count(f"- {name} (failed: ") == 1
                and f"- {name} (failed: no config.toml)\n" in self.failing.stdout
                and f"Running test {name}\n" not in self.failing.stdout,
                self.failing,
                "A directory with hash files, but without a config.toml file, "
                "must be reported once as a failed test, without being run.",
            )

    def test_hash_mismatch_fails_the_test(self) -> None:
        for name in ("config.json", "generation_config.json"):
            self.check(
                "Test stale has FAILED!\n"
                f"Output file {name} doesn't match any valid hash.\n"
                in self.failing.stdout,
                self.failing,
                "A test must fail when an output file matches none of the hashes "
                "listed for it, even if it matches a hash listed for another file.",
            )

    def test_name_that_is_too_long_for_a_file_is_reported_as_missing(self) -> None:
        self.check(
            f"Test stale has FAILED!\nOutput file {LONG_NAME} is missing.\n"
            in self.failing.stdout,
            self.failing,
            "A listed name that the file system can't hold "
            "must be reported as a missing output file.",
        )

    def test_output_directory_that_cannot_be_removed_fails_the_test(self) -> None:
        self.check_heretic_leaves_checkpoints()

        # The output of the earlier run matches the hash file. It can't be removed,
        # because shutil.rmtree refuses to remove a symbolic link.
        directory = self.root / "undeletable"
        output = self.root / "undeletable-output"
        output.mkdir()
        (output / "x.bin").write_bytes(b"stale\n")
        add_test(
            directory / "t1",
            self.config,
            {"SHA256SUMS.linux": {"x.bin": hashlib.sha256(b"stale\n").hexdigest()}},
        )
        (directory / "t1" / "model").symlink_to(output, target_is_directory=True)
        # The output of t2 is a symbolic link to a directory that doesn't exist.
        add_test(
            directory / "t2",
            self.config,
            {"SHA256SUMS.linux": {"config.json": self.hashes["config.json"]}},
        )
        (directory / "t2" / "model").symlink_to(
            self.root / "undeletable-missing", target_is_directory=True
        )

        result = run_tests(directory)

        for name in ("t1", "t2"):
            self.check(
                result.returncode == 1
                and f"Test {name} has FAILED!\n"
                "The output of an earlier run could not be removed.\n"
                in result.stdout
                and not (directory / name / "checkpoints").exists(),
                result,
                "A test must fail, without being run, when the output directory of "
                "an earlier run can't be removed, even if its content matches the "
                f"hashes or it is a link to nowhere ({name}).",
            )

    def test_hash_mismatch_message_gives_the_valid_and_the_actual_hash(self) -> None:
        self.check(
            any(
                "Test mismatch has FAILED!\n"
                "Output file config.json doesn't match any valid hash.\n\n"
                f"Valid hashes:\n{first}\n{second}\n\n"
                f"Actual hash:\n{self.hashes['config.json']}\n" in self.failing.stdout
                # The order of the valid hashes is not defined.
                for first, second in (
                    (WRONG_HASH, OTHER_WRONG_HASH),
                    (OTHER_WRONG_HASH, WRONG_HASH),
                )
            ),
            self.failing,
            "The message about a hash mismatch must give "
            "each valid hash on a line of its own, and the actual hash.",
        )

    def test_summary_names_the_failed_files(self) -> None:
        self.check(
            f"- stale (failed: x.bin, {', '.join(OUTPUT_FILES)}, {LONG_NAME})\n"
            in self.failing.stdout,
            self.failing,
            "The summary must name each failed test and its failed files.",
        )

    def test_hashes_of_one_test_are_not_used_for_another(self) -> None:
        self.check(
            f"- stale (failed: x.bin, {', '.join(OUTPUT_FILES)}, {LONG_NAME})\n"
            in self.failing.stdout
            and "- mismatch (failed: config.json)\n" in self.failing.stdout,
            self.failing,
            "The output of a test must only be compared with the hashes "
            "from its own hash files.",
        )

    def test_runner_fails_when_a_test_failed(self) -> None:
        self.assertTrue(
            (self.root / "failing" / "ok" / "model" / "config.json").is_file(),
            "The test that was expected to pass next to the failing ones was not run.",
        )
        self.check(
            self.failing.returncode == 1
            and self.failing.stderr.endswith("Tests failed.\n")
            and "Test ok has FAILED!" not in self.failing.stdout
            and "- ok (failed: " not in self.failing.stdout,
            self.failing,
            'The runner must end with "Tests failed." and exit code 1 when a test '
            "failed, even if another test passed, and must not report the latter "
            "as failed.",
        )

    def test_fully_listed_output_is_not_reported_as_unlisted(self) -> None:
        self.check(
            "NOTE: Test stale " not in self.failing.stdout,
            self.failing,
            "There must be no note about unlisted output files "
            "when every output file is listed.",
        )

    def test_unlisted_output_file_is_reported(self) -> None:
        # pass-2 only lists config.json. The order of the names is not defined.
        note = re.search(
            r"^NOTE: Test pass-2 has output files that are not listed in any hash "
            r"file and were not checked: (.*)$",
            self.passing.stdout,
            re.MULTILINE,
        )
        self.check(
            "NOTE: Test pass has output files that are not listed in any hash file "
            "and were not checked: chat_template.jinja\n"
            in self.passing.stdout
            and self.passing.stdout.count("NOTE: Test pass has output files") == 1
            and note is not None
            and sorted(note[1].split(", "))
            == sorted(name for name in OUTPUT_FILES if name != "config.json"),
            self.passing,
            "Output files that no hash file lists must be reported once per test, "
            "separated by commas.",
        )

    def test_directory_among_output_files_is_reported_as_missing(self) -> None:
        self.check(
            "Test subdir-listed has FAILED!\nOutput file sub is missing.\n"
            in self.subfolder.stdout
            and "- subdir-listed (failed: sub)\n" in self.subfolder.stdout
            and "Traceback" not in self.subfolder.stderr,
            self.subfolder,
            "A listed name that is a directory in the output must be reported "
            "as a missing output file, without a traceback.",
        )

    def test_unlisted_output_without_a_dot_is_reported(self) -> None:
        self.check(
            "NOTE: Test subdir-unlisted has output files that are not listed in any "
            "hash file and were not checked: sub\n" in self.subfolder.stdout,
            self.subfolder,
            "Output names without a dot, such as a directory, must be reported "
            "when no hash file lists them.",
        )

    def test_unlisted_output_files_of_a_failed_test_are_reported(self) -> None:
        self.check(
            "NOTE: Test mismatch has output files that are not listed in any hash "
            "file and were not checked: " in self.failing.stdout,
            self.failing,
            "Output files that no hash file lists must be reported "
            "even when the test failed.",
        )

    def test_matching_output_passes(self) -> None:
        self.check(
            (self.root / "passing" / "pass" / "checkpoints").exists()
            and "Test pass has FAILED!" not in self.passing.stdout,
            self.passing,
            "A test must pass when every listed output file matches "
            "a valid hash from any of its hash files, in upper or lower case, "
            'with or without an asterisk or "./" before the file name. '
            "Blank lines and empty hash files must be ignored.",
        )

    def test_heretic_is_run_from_the_project_in_the_test_directory(self) -> None:
        self.check(
            (self.root / "passing" / "pass" / "model" / "config.json").is_file()
            and "heretic exited with code" not in self.passing.stdout,
            self.passing,
            "heretic must be run from the project of the test runner (--project), "
            "even when the folder of the runner holds another project, "
            "and in the directory of the test (--directory).",
        )

    def test_passed_test_does_not_end_the_run(self) -> None:
        for name in ("pass", "pass-2"):
            self.check(
                (self.root / "passing" / name / "checkpoints").exists(),
                self.passing,
                "A passed test must not keep the remaining tests from being run "
                f"({name} was not run).",
            )

    def test_each_test_that_is_run_is_announced(self) -> None:
        for name in ("pass", "pass-2"):
            self.check(
                f"Running test {name}\n" in self.passing.stdout,
                self.passing,
                "The runner must announce each test that it runs.",
            )

    def test_runner_succeeds_when_no_test_failed(self) -> None:
        self.check(
            self.passing.returncode == 0
            and self.passing.stdout.endswith("All tests passed (2 run, 3 skipped).\n"),
            self.passing,
            "The runner must report how many tests were run and skipped, "
            "and exit with code 0, when no test failed.",
        )

    def test_test_without_hash_file_is_skipped(self) -> None:
        skipped = re.search(
            r"^Skipped tests \(no hash file\): (.*)$",
            self.passing.stdout,
            re.MULTILINE,
        )
        self.check(
            skipped is not None
            # The order in which the tests are found is not defined.
            and sorted(skipped[1].split(", ")) == ["nohash-1", "nohash-2", "nohash-3"]
            and "Running test nohash-" not in self.passing.stdout,
            self.passing,
            "The tests without a hash file, and nothing else, "
            "must be reported as skipped and not be run.",
        )

    def test_skipped_tests_are_reported_with_how_to_run_them(self) -> None:
        self.check(
            re.search(
                r"^Skipped tests \(no hash file\): .*\n"
                r"To run them, add a SHA256SUMS\.LABEL file to their folders, as "
                r'described in "How to add a new test" in tests/README\.md\.\n',
                self.passing.stdout,
                re.MULTILINE,
            )
            is not None,
            self.passing,
            "The report of skipped tests must say how to make them run.",
        )

    def test_skipped_test_is_reported_when_another_test_failed(self) -> None:
        self.check(
            "Skipped tests (no hash file): nohash\n" in self.failing.stdout,
            self.failing,
            "A test without a hash file must be reported as skipped "
            "even when another test failed.",
        )

    def test_directory_without_config_and_hash_file_is_ignored(self) -> None:
        self.check(
            "no-test-here" not in self.passing.stdout,
            self.passing,
            "A directory with neither a config.toml nor a hash file must be ignored.",
        )


if __name__ == "__main__":
    unittest.main()
