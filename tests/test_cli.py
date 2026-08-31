import unittest

from inference_fabric.cli import build_parser


class CliTests(unittest.TestCase):
    def test_required_commands_exist(self):
        parser = build_parser()
        for command in ("doctor", "paths", "status", "probe", "connect", "serve", "trace", "qualify"):
            args = parser.parse_args([command])
            self.assertTrue(callable(args.func))

    def test_turn4_commands_exist(self):
        parser = build_parser()
        for argv in (("cache", "stats"), ("cache", "clear"), ("artifact", "hash", __file__)):
            args = parser.parse_args(list(argv))
            self.assertTrue(callable(args.func))

    def test_turn5_commands_exist(self):
        parser = build_parser()
        args = parser.parse_args(["cache", "search", "what is mitosis"])
        self.assertTrue(callable(args.func))

    def test_turn7_continuity_commands_exist(self):
        parser = build_parser()
        commands = (
            ["memory", "project", "add", "Inference Accelerator", "--use"],
            ["memory", "project", "list"],
            ["memory", "project", "use", "project:x"],
            ["memory", "task", "add", "Benchmark"],
            ["memory", "task", "list"],
            ["memory", "remember", "Decision", "--content", "Use SQLite"],
            ["memory", "episode", "add", "Session", "--content", "Worked on cache"],
            ["memory", "checkpoint", "Current state", "--content", "Ready to test"],
            ["memory", "search", "cache benchmark"],
            ["memory", "current"],
        )
        for argv in commands:
            args = parser.parse_args(argv)
            self.assertTrue(callable(args.func))

    def test_turn10_ab_benchmark_command_exists(self):
        parser = build_parser()
        args = parser.parse_args(["bench", "ab", "--users", "2", "--repeats", "1", "--profile", "exact"])
        self.assertTrue(callable(args.func))
        self.assertEqual(args.profile, "exact")
        self.assertEqual(args.users, 2)

    def test_turn9_live_benchmark_commands_exist(self):
        parser = build_parser()
        args = parser.parse_args(["bench", "baseline", "--users", "1", "--repeats", "1"])
        self.assertTrue(callable(args.func))
        self.assertEqual(args.users, 1)

    def test_turn6_context_compiler_flags_exist(self):
        parser = build_parser()
        args = parser.parse_args([
            "serve",
            "--answer-basis-threshold", "0.42",
            "--answer-basis-max-tokens", "256",
            "--answer-basis-limit", "1",
        ])
        self.assertEqual(args.answer_basis_threshold, 0.42)
        self.assertEqual(args.answer_basis_max_tokens, 256)
        self.assertEqual(args.answer_basis_limit, 1)



    def test_turn15_live_matrix_command_exists(self):
        parser = build_parser()
        args = parser.parse_args(["bench", "live", "--mode", "quick", "--backend-cache", "isolated", "--skip-qualify"])
        self.assertEqual(args.func.__name__, "cmd_bench_live")
        self.assertEqual(args.backend_cache, "isolated")
        args = parser.parse_args(["bench", "ab", "--profile", "paraphrase", "--backend-cache", "off"])
        self.assertEqual(args.profile, "paraphrase")
        self.assertEqual(args.backend_cache, "off")

    def test_turn16_safe_defaults_and_connect_exist(self):
        parser = build_parser()
        connect = parser.parse_args(["connect", "--auto", "--backend-hint", "tq3"])
        self.assertEqual(connect.func.__name__, "cmd_connect")
        serve = parser.parse_args(["serve"])
        self.assertFalse(serve.enable_answer_basis)
        opted_in = parser.parse_args(["serve", "--enable-answer-basis"])
        self.assertTrue(opted_in.enable_answer_basis)

    def test_turn17_mixed_workload_command_exists(self):
        parser = build_parser()
        args = parser.parse_args([
            "bench", "mixed", "--mode", "quick", "--backend-cache", "isolated",
            "--workers", "4", "--burst-workers", "8",
        ])
        self.assertEqual(args.func.__name__, "cmd_bench_mixed")
        self.assertEqual(args.mode, "quick")
        self.assertEqual(args.backend_cache, "isolated")
        self.assertEqual(args.workers, 4)
        self.assertEqual(args.burst_workers, 8)

    def test_turn11_diagnose_and_concurrent_profile_exist(self):
        parser = build_parser()
        args = parser.parse_args(["bench", "diagnose"])
        self.assertEqual(args.func.__name__, "cmd_bench_diagnose")
        args = parser.parse_args(["bench", "ab", "--profile", "concurrent", "--workers", "8"])
        self.assertEqual(args.profile, "concurrent")



if __name__ == "__main__":
    unittest.main()
