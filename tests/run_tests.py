# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path


def get_file_sha256(file_path: str | Path) -> str:
    with open(file_path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


script_directory = Path(__file__).resolve().parent

project_directory = script_directory.parent

# For tracking failures as (test_name, [failed_files_or_reasons]), successful runs,
# and tests that were skipped because they have no hash file.
failed_tests: list[tuple[str, list[str]]] = []
passed_tests: list[str] = []
skipped_tests: list[str] = []

for test_directory in script_directory.iterdir():
    if test_directory.is_dir():
        config_file = test_directory / "config.toml"
        hash_files = list(test_directory.glob("SHA256SUMS.*"))

        if config_file.is_file() and not hash_files:
            skipped_tests.append(test_directory.name)

        # Hashes that nothing is compared against must not go unnoticed.
        if hash_files and not config_file.is_file():
            print(
                f"Test {test_directory.name} has FAILED!\n"
                f"It has hash files, but no config.toml.\n"
            )
            failed_tests.append((test_directory.name, ["no config.toml"]))

        if config_file.is_file() and hash_files:
            print("#" * 50)
            print(f"Running test {test_directory.name}")
            print("#" * 50)
            print()

            # The hash files are read before the run, so that a hash file
            # that can't be read fails the test without running it.
            valid_hashes: dict[str, set[str]] = {}

            try:
                for hash_file in hash_files:
                    with open(hash_file, "r", encoding="utf-8") as file:
                        for number, line in enumerate(file, start=1):
                            if line.strip():
                                fields = line.split()

                                if len(fields) != 2:
                                    raise ValueError(
                                        f"line {number} is not a hash "
                                        f"followed by a file name"
                                    )

                                sha256, filename = fields
                                filename = filename.removeprefix("*")

                                # Only files in the output folder are checked.
                                parts = Path(filename).parts

                                if (
                                    Path(filename).anchor
                                    or len(parts) != 1
                                    or parts[0] == ".."
                                ):
                                    raise ValueError(
                                        f"line {number} doesn't name a file "
                                        f"in the output folder"
                                    )

                                # "./name" and "name" are the same file.
                                filename = parts[0]

                                if filename not in valid_hashes:
                                    valid_hashes[filename] = set()

                                valid_hashes[filename].add(sha256.lower())
            except (OSError, ValueError) as error:
                print(
                    f"Test {test_directory.name} has FAILED!\n"
                    f"Hash file {hash_file.name} could not be read: {error}\n"
                )
                failed_tests.append((test_directory.name, ["unreadable hash file"]))
                continue

            # Without any hash to compare against, nothing would be checked.
            if not valid_hashes:
                print(
                    f"Test {test_directory.name} has FAILED!\n"
                    f"Its hash files don't list any file.\n"
                )
                failed_tests.append((test_directory.name, ["no hashes listed"]))
                continue

            # Remove the output of earlier runs, so that stale files
            # cannot be mistaken for the output of this run.
            shutil.rmtree(test_directory / "model", ignore_errors=True)

            # A dangling symbolic link doesn't exist, but can't be written to.
            if os.path.lexists(test_directory / "model"):
                print(
                    f"Test {test_directory.name} has FAILED!\n"
                    f"The output of an earlier run could not be removed.\n"
                )
                failed_tests.append((test_directory.name, ["stale output not removed"]))
                continue

            result = subprocess.run(
                [
                    "uv",
                    "run",
                    "--project",
                    project_directory,
                    "--directory",
                    test_directory,
                    "heretic",
                ],
                check=False,
            )

            print()

            if result.returncode != 0:
                print(
                    f"Test {test_directory.name} has FAILED!\n"
                    f"heretic exited with code {result.returncode}.\n"
                )
                failed_tests.append(
                    (test_directory.name, [f"heretic exit code {result.returncode}"])
                )
                continue

            # Track which specific files failed within this test directory.
            failed_files: list[str] = []
            for filename, hashes in valid_hashes.items():
                # Unlike Path.is_file, this doesn't raise for a name that
                # the file system can't hold on any supported Python version.
                if not os.path.isfile(test_directory / "model" / filename):
                    print(
                        f"Test {test_directory.name} has FAILED!\n"
                        f"Output file {filename} is missing.\n"
                    )
                    failed_files.append(filename)
                    continue

                sha256 = get_file_sha256(test_directory / "model" / filename)

                if sha256.lower() not in hashes:
                    print(
                        f"Test {test_directory.name} has FAILED!\n"
                        f"Output file {filename} doesn't match any valid hash.\n\n"
                        f"Valid hashes:\n"
                        f"{chr(10).join(hashes)}\n\n"
                        f"Actual hash:\n"
                        f"{sha256}\n"
                    )
                    failed_files.append(filename)

            unchecked_files = [
                file.name
                for file in (test_directory / "model").glob("*")
                if file.name not in valid_hashes
            ]
            if unchecked_files:
                print(
                    f"NOTE: Test {test_directory.name} has output files that are "
                    f"not listed in any hash file and were not checked: "
                    f"{', '.join(unchecked_files)}\n"
                )

            if failed_files:
                failed_tests.append((test_directory.name, failed_files))
            else:
                passed_tests.append(test_directory.name)

if skipped_tests:
    print(f"Skipped tests (no hash file): {', '.join(skipped_tests)}")
    print(
        "To run them, add a SHA256SUMS.LABEL file to their folders, as described "
        'in "How to add a new test" in tests/README.md.'
    )

if failed_tests:
    print("#" * 50)
    print("Summary of test failures:")
    for test_name, files in failed_tests:
        files_str = ", ".join(files)
        print(f"- {test_name} (failed: {files_str})")
    print("#" * 50)
    sys.exit("Tests failed.")
elif not passed_tests:
    sys.exit("No tests were run.")
else:
    print(f"All tests passed ({len(passed_tests)} run, {len(skipped_tests)} skipped).")
