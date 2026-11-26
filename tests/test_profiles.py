#!/usr/bin/env python3
from __future__ import annotations

import os
import subprocess
import unittest
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent.parent
COMMON_SH = PROJECT_DIR / "scripts" / "common.sh"
PROFILES_DIR = PROJECT_DIR / "profiles"

REQUIRED_KEYS = {
    "INSTANCE_NAME",
    "VLLM_IMAGE",
    "MODEL_SOURCE",
    "MODEL_ID",
    "MODEL_REVISION",
    "DTYPE",
    "KV_CACHE_DTYPE",
    "GPU_IDS",
    "TP_SIZE",
    "LLM_API_HOST",
    "LLM_API_PORT",
    "LLM_SERVED_MODEL_NAME",
    "LLM_CONTAINER_NAME",
    "ADMISSION_CONTAINER_NAME",
    "DOCKER_NETWORK_NAME",
    "LONG_REQUEST_THRESHOLD_TOKENS",
    "MAX_CONCURRENT_LONG_REQUESTS",
    "LONG_REQUEST_QUEUE_CAPACITY",
    "LONG_REQUEST_QUEUE_TIMEOUT_SECONDS",
    "ADMISSION_MAX_REQUEST_BYTES",
    "ADMISSION_UPSTREAM_TIMEOUT_SECONDS",
    "ADMISSION_TOKENIZER_TIMEOUT_SECONDS",
    "MAX_MODEL_LEN",
    "MAX_NUM_SEQS",
    "MAX_NUM_BATCHED_TOKENS",
    "GPU_MEMORY_UTILIZATION",
}


def parse_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key] = value.strip().strip('"').strip("'")
    return values


def source_profile(profile: str, variable: str) -> subprocess.CompletedProcess[str]:
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"LLM_PROFILE", "LLM_ENV_FILE"}
    }
    env["LLM_PROFILE"] = profile
    script = f'source "{COMMON_SH}" >/dev/null; printf "%s" "${{{variable}}}"'
    return subprocess.run(
        ["bash", "-c", script],
        cwd=PROJECT_DIR,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


class ProfileFilesTest(unittest.TestCase):
    def test_profiles_exist(self) -> None:
        self.assertTrue((PROFILES_DIR / "qwen3.8-27b.env").is_file())
        self.assertTrue((PROFILES_DIR / "qwen3.5-9b-a.env").is_file())
        self.assertTrue((PROFILES_DIR / "qwen3.5-9b-b.env").is_file())

    def test_profiles_define_required_keys(self) -> None:
        for path in sorted(PROFILES_DIR.glob("*.env")):
            with self.subTest(profile=path.stem):
                keys = set(parse_env_file(path))
                missing = REQUIRED_KEYS.difference(keys)
                self.assertEqual(missing, set(), f"{path.name} missing {missing}")

    def test_profiles_use_distinct_instances(self) -> None:
        profiles = {
            path.stem: parse_env_file(path)
            for path in sorted(PROFILES_DIR.glob("*.env"))
        }
        for key in (
            "INSTANCE_NAME",
            "LLM_API_PORT",
            "LLM_CONTAINER_NAME",
            "ADMISSION_CONTAINER_NAME",
            "DOCKER_NETWORK_NAME",
        ):
            values = [profile[key] for profile in profiles.values()]
            self.assertEqual(len(values), len(set(values)), f"duplicate {key}")

        gpu_ids = {
            gpu_id
            for profile in profiles.values()
            for gpu_id in profile["GPU_IDS"].split(",")
        }
        # Distinct GPUs are not required (time-sharing is allowed), so only
        # assert that each profile records a non-empty allocation.
        self.assertTrue(gpu_ids)

    def test_replicas_of_same_model_use_disjoint_gpus(self) -> None:
        by_model: dict[str, list[tuple[str, set[str]]]] = {}
        for path in sorted(PROFILES_DIR.glob("*.env")):
            profile = parse_env_file(path)
            by_model.setdefault(profile["LLM_SERVED_MODEL_NAME"], []).append(
                (path.stem, set(profile["GPU_IDS"].split(",")))
            )
        for served_name, replicas in by_model.items():
            used: set[str] = set()
            for name, gpus in replicas:
                overlap = used.intersection(gpus)
                self.assertFalse(
                    overlap,
                    f"{name} shares GPU {sorted(overlap)} with another "
                    f"{served_name} replica",
                )
                used.update(gpus)

    def test_9b_replicas_share_model_alias(self) -> None:
        replica_a = parse_env_file(PROFILES_DIR / "qwen3.5-9b-a.env")
        replica_b = parse_env_file(PROFILES_DIR / "qwen3.5-9b-b.env")
        self.assertEqual(
            replica_a["LLM_SERVED_MODEL_NAME"],
            replica_b["LLM_SERVED_MODEL_NAME"],
        )
        self.assertEqual(replica_a["MODEL_ID"], replica_b["MODEL_ID"])
        self.assertEqual(
            replica_a["MODEL_REVISION"],
            replica_b["MODEL_REVISION"],
        )
        self.assertEqual(replica_a["GPU_IDS"], "0")
        self.assertEqual(replica_b["GPU_IDS"], "1")
        primary = parse_env_file(PROFILES_DIR / "qwen3.8-27b.env")
        self.assertEqual(primary["GPU_IDS"], "6,7")
        self.assertEqual(replica_a["MODEL_SOURCE"], "modelscope")
        self.assertEqual(primary["MODEL_SOURCE"], "huggingface")

    def test_replicas_do_not_overlap_legacy_deployment(self) -> None:
        legacy_env = PROJECT_DIR / ".env"
        if not legacy_env.is_file():
            self.skipTest("no legacy .env in this checkout")
        legacy_gpus = set(parse_env_file(legacy_env)["GPU_IDS"].split(","))
        for profile_path in (
            PROFILES_DIR / "qwen3.5-9b-a.env",
            PROFILES_DIR / "qwen3.5-9b-b.env",
        ):
            profile = parse_env_file(profile_path)
            replica_gpus = set(profile["GPU_IDS"].split(","))
            self.assertFalse(
                legacy_gpus.intersection(replica_gpus),
                f"{profile_path.name} overlaps legacy GPUs {sorted(legacy_gpus)}",
            )


class ProfileLoadingTest(unittest.TestCase):
    def test_profile_values_are_loaded(self) -> None:
        result = source_profile("qwen3.5-9b-b", "LLM_API_PORT")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "18002")

        result = source_profile("qwen3.5-9b-b", "INSTANCE_NAME")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "qwen35-9b-b")

    def test_instance_name_defaults_for_legacy_env(self) -> None:
        if not (PROJECT_DIR / ".env").is_file():
            self.skipTest("no legacy .env in this checkout")
        env = {
            key: value
            for key, value in os.environ.items()
            if key not in {"LLM_PROFILE", "LLM_ENV_FILE"}
        }
        script = (
            f'source "{COMMON_SH}" >/dev/null; '
            'printf "%s %s" "$INSTANCE_NAME" "$LLM_SERVED_MODEL_NAME"'
        )
        result = subprocess.run(
            ["bash", "-c", script],
            cwd=PROJECT_DIR,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        instance_name, served_name = result.stdout.split(" ")
        self.assertEqual(instance_name, served_name)

    def test_missing_profile_fails(self) -> None:
        result = source_profile("does-not-exist", "INSTANCE_NAME")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Profile not found", result.stderr)

    def test_invalid_profile_name_fails(self) -> None:
        for name in ("../etc/passwd", "Bad Name", "UPPER"):
            with self.subTest(name=name):
                result = source_profile(name, "INSTANCE_NAME")
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Invalid profile name", result.stderr)


if __name__ == "__main__":
    unittest.main()
