"""Check profile-to-container demo routing without Slurm, models or hardware."""
from pathlib import Path
import subprocess
import unittest


COMMON = Path(__file__).resolve().parents[1] / 'scripts/split/common.sh'


class DemoProfileTests(unittest.TestCase):
    def configure(self, profile):
        return subprocess.run(
            ['bash', '-eu', '-c', 'source "$1"\n' + profile + '\n'
             'configure_learner_demos\n'
             'printf "%s\\0" ARGS "${DEMO_ARGS[@]}" '
             'BINDS "${DEMO_BINDS[@]}" SOURCES "${DEMO_SOURCES[@]}"',
             'test', str(COMMON)],
            capture_output=True, text=True, check=False,
        )

    def test_routes_each_robot_to_its_own_mount_and_cli_flag(self):
        result = self.configure('NUM_ROBOTS=2\nROBOT_DEMOS=("/r0 demo" "/r1 demo")')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.split('\0')[:-1], [
            'ARGS', '--robot_dataset_path=/r0 demo', '--robot_dataset_path=/r1 demo',
            'BINDS', '/r0 demo:/r0 demo:ro', '/r1 demo:/r1 demo:ro',
            'SOURCES', '/r0 demo', '/r1 demo',
        ])

    def test_single_robot_uses_the_same_array_interface(self):
        result = self.configure('NUM_ROBOTS=1\nROBOT_DEMOS=(/r0)')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.split('\0')[:-1], [
            'ARGS', '--robot_dataset_path=/r0', 'BINDS', '/r0:/r0:ro', 'SOURCES', '/r0',
        ])

    def test_obsolete_demo_variable_does_not_override_robot_paths(self):
        result = self.configure('DEMO=/old\nNUM_ROBOTS=1\nROBOT_DEMOS=(/r0)')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, self.configure('NUM_ROBOTS=1\nROBOT_DEMOS=(/r0)').stdout)

    def test_bad_profiles_fail_before_launch(self):
        profiles = [
            ('NUM_ROBOTS=2\nDEMO=/mixed', 'Set ROBOT_DEMOS'),
            ('NUM_ROBOTS=2\nROBOT_DEMOS=(/r0)', 'exactly NUM_ROBOTS'),
            ('NUM_ROBOTS=1\nROBOT_DEMOS=()', 'exactly NUM_ROBOTS'),
            ('ROBOT_DEMOS=(/r0 "")', 'Missing ROBOT_DEMOS[1]'),
            ('ROBOT_DEMOS=([0]=/r0 [2]=/r1)', 'Missing ROBOT_DEMOS[1]'),
            ('ROBOT_DEMOS=(relative /r1)', 'absolute path'),
            ('ROBOT_DEMOS=(/r0:invalid /r1)', "without ':' or ','"),
            ('ROBOT_DEMOS=(/r0,invalid /r1)', "without ':' or ','"),
            ('ROBOT_DEMOS=/r0', 'Bash indexed array'),
            ('', 'Set ROBOT_DEMOS'),
        ]
        for profile, error in profiles:
            with self.subTest(profile=profile):
                result = self.configure(profile)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn(error, result.stderr)
                self.assertEqual(result.stdout, '')


if __name__ == '__main__':
    unittest.main()
