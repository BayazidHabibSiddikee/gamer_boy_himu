"""Prioritize a number key when the instructions explicitly tie it to starting."""
import re
from o1_actions import parse_option


class NumberStartAgent(QuickStartAgent):
    def _new_game(self, info):
        super()._new_game(info)
        controls = (info or {}).get('controls') or ''
        match = re.search(
            r"\b(?:press|tap|hit)\s+(?:the\s+)?(?:key\s+)?['\x22\[]?([0-9])['\x22\]]?"
            r"\s+(?:key\s+)?to\s+(?:start|begin|play)\b", controls, re.I)
        if match:
            self.start_option = parse_option('tap ' + match[1])
