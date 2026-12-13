"""Decode terminal text into shortcut keys, including the Korean 2-set layout.

SSH terminals carry text, not physical key codes. UTF-8 characters and escape
sequences can span reads; neither their bytes nor arrow-key digits are commands.
"""
import codecs


_KOREAN_KEYS = dict(zip(
    'ㅂㅈㄷㄱㅅㅛㅕㅑㅐㅔㅁㄴㅇㄹㅎㅗㅓㅏㅣㅋㅌㅊㅍㅠㅜㅡ',
    'qwertyuiopasdfghjklzxcvbnm',
))
_KOREAN_KEYS.update(dict(zip('ㅃㅉㄸㄲㅆㅒㅖ', 'qwertop')))


class TerminalKeys:
    def __init__(self):
        self.reset()

    def reset(self):
        self.decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
        self.escape = None

    def feed(self, data):
        keys = []
        for char in self.decoder.decode(data):
            if self.escape == 'prefix':
                self.escape = 'sequence' if char in '[O' else None
                continue
            if self.escape == 'sequence':
                if '@' <= char <= '~':
                    self.escape = None
                continue
            if char == '\x1b':
                self.escape = 'prefix'
                continue
            key = _KOREAN_KEYS.get(char, char.lower() if char.isascii() else char)
            keys.append(key.encode('utf-8'))
        return keys
