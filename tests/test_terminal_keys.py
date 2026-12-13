"""Terminal input decoding without a live terminal, network or robot."""
from pathlib import Path
import runpy
import unittest


TerminalKeys = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                                 'expo_ft/env/terminal_keys.py'))['TerminalKeys']


class TerminalKeysTests(unittest.TestCase):
    def test_english_case_and_korean_command_equivalents(self):
        parser = TerminalKeys()
        self.assertEqual(parser.feed(b'MRTQmrtq01 '),
                         [bytes([c]) for c in b'mrtqmrtq01 '])
        self.assertEqual(parser.feed('ㅡㄱㅅㅂ'.encode()), [b'm', b'r', b't', b'q'])

    def test_utf8_split_between_reads_does_not_lose_commands(self):
        encoded = 'ㅡㄱㅅㅂ'.encode()
        for split in range(1, len(encoded)):
            with self.subTest(split=split):
                parser = TerminalKeys()
                self.assertEqual(parser.feed(encoded[:split]) + parser.feed(encoded[split:]),
                                 [b'm', b'r', b't', b'q'])
        parser = TerminalKeys()
        actual = []
        for byte in '1ㅡ0'.encode():
            actual.extend(parser.feed(bytes([byte])))
        self.assertEqual(actual, [b'1', b'm', b'0'])

    def test_ansi_keys_cannot_accidentally_start_or_discard_robots(self):
        encoded = b'\x1b[1;2A\x1bOP\x1b[10~0\x1b[11~1'
        for split in range(1, len(encoded)):
            with self.subTest(split=split):
                parser = TerminalKeys()
                self.assertEqual(parser.feed(encoded[:split]) + parser.feed(encoded[split:]),
                                 [b'0', b'1'])


if __name__ == '__main__':
    unittest.main()
