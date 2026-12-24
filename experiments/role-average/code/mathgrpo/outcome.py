"""A label-blind final-answer extractor and exact, integer-only outcome reward."""

from __future__ import annotations

import math
import re
from fractions import Fraction
from typing import NamedTuple


class Parsed(NamedTuple):
    value: int | None
    source: str


MAX_FIELD = 192
LIMIT = 64
BOX = re.compile(r"\\(?:boxed|fbox)\s*\{")
OPEN = re.compile(r"<answer>", re.I)
CLOSE = re.compile(r"</answer>", re.I)
FINAL = re.compile(
    r"(?:\b(?:final\s+)?answer(?:\s+is|\s*=|\s*:)|\bfinal\s*:|####)\s*(?:[:=]\s*)?([^:\n]{1,192})$",
    re.IGNORECASE,
)
NUMBER = re.compile(r"(?:[0-9]{1,3}(?:,[0-9]{3}){1,20}|[0-9]{1,64})(?:\.[0-9]{1,24})?")
TOKEN = re.compile(NUMBER.pattern + r"|\\(?:dfrac|tfrac|frac|sqrt)|\*\*|[()+*/^{}-]")
MATH = (("$$", "$$"), ("$", "$"), (r"\(", r"\)"), (r"\[", r"\]"), ("**", "**"))
CLOSE_TAIL = re.compile(r"(?:\s|[.,!;:$*]|\\[)\]]|</answer>|</reasoning>|<end_of_turn>)*\Z", re.I)


def _bounded(v: Fraction):
    if max(v.numerator.bit_length(), v.denominator.bit_length()) > 320:
        raise ValueError("oversize intermediate")
    return v


class _Arithmetic:
    """Parse a small exact scalar grammar. Only explicit arithmetic can combine operands."""

    def __init__(self, text):
        self.tokens = TOKEN.findall(text)
        if "".join(self.tokens) != re.sub(r"\s+", "", text) or len(self.tokens) > 48:
            raise ValueError("unsupported characters")
        self.i = 0

    @property
    def next(self):
        return self.tokens[self.i] if self.i < len(self.tokens) else None

    def take(self, expected=None):
        t = self.next
        if t is None or (expected and t != expected):
            raise ValueError("incomplete expression")
        self.i += 1
        return t

    def group(self):
        self.take("{")
        result = self.sum()
        self.take("}")
        return result

    def atom(self):
        if self.next == "{":
            return self.group()
        token = self.take()
        if token == "(":
            v = self.sum()
            self.take(")")
            return v
        if token in (r"\frac", r"\tfrac", r"\dfrac"):
            return _bounded(self.group() / self.group())
        if token == r"\sqrt":
            inside = self.group()
            p = math.isqrt(inside.numerator)
            q = math.isqrt(inside.denominator)
            if p * p != inside.numerator or q * q != inside.denominator:
                raise ValueError("non-rational square root")
            return Fraction(p, q)
        if not NUMBER.fullmatch(token):
            raise ValueError("expected scalar")
        return _bounded(Fraction(token.replace(",", "")))

    def power(self):
        sign = 1
        if self.next in ("+", "-"):
            sign = -1 if self.take() == "-" else 1
        v = self.atom()
        if self.next in ("^", "**"):
            self.take()
            n = self.atom()
            if n.denominator != 1 or abs(n) > 64 or (v == 0 and n == 0):
                raise ValueError("unsupported exponent")
            v = _bounded(v ** int(n))
        return sign * v

    def product(self):
        v = self.power()
        while self.next in ("*", "/"):
            op = self.take()
            b = self.power()
            v = _bounded(v * b if op == "*" else v / b)
        return v

    def sum(self):
        v = self.product()
        while self.next in ("+", "-"):
            op = self.take()
            b = self.product()
            v = _bounded(v + b if op == "+" else v - b)
        return v

    def evaluate(self):
        result = self.sum()
        if self.i != len(self.tokens) or result.denominator != 1:
            raise ValueError("ambiguous or noninteger value")
        if len(str(abs(result.numerator))) > LIMIT:
            raise ValueError("oversize integer")
        return int(result)


def _box(text, start):
    depth = 1
    for pos in range(start, min(start + MAX_FIELD + 1, len(text))):
        if text[pos] == "{":
            depth += 1
        elif text[pos] == "}":
            depth -= 1
            if not depth:
                return text[start:pos], text[pos + 1 :]
    return None, None


def integer(field):
    if not field or len(field) > MAX_FIELD:
        return None
    x = field.strip().removesuffix(".").strip()
    if not x or x.endswith("."):
        return None
    for _ in range(4):
        if match := BOX.match(x):
            inner, tail = _box(x, match.end())
            if inner is None or not CLOSE_TAIL.fullmatch(tail):
                return None
            x = inner.strip()
            continue
        for first, last in MATH:
            if len(x) >= len(first) + len(last) and x.startswith(first) and x.endswith(last):
                x = x[len(first) : -len(last)].strip()
                break
        else:
            break
    x = x.replace("\N{MINUS SIGN}", "-").replace("\N{MULTIPLICATION SIGN}", "*")
    x = re.sub(r"\\(?:left|right|displaystyle)(?![A-Za-z])", "", x)
    x = re.sub(r"\\(?:times|cdot)(?![A-Za-z])", "*", x)
    x = x.replace(r"\, ", ",").replace(r"\,", ",")
    x = re.sub(r"^[a-zA-Z]\s*=\s*", "", x)
    parts = x.split("=")
    if len(parts) > 3 or any(re.search(r"(?:^|\s)[+-]\s*[+-]|\.\.", p) for p in parts):
        return None
    try:
        answers = [_Arithmetic(p).evaluate() for p in parts]
        return answers[0] if len(set(answers)) == 1 else None
    except (ArithmeticError, ValueError):
        return None


def extract(response):
    """Choose one final field without using the reference. Intermediate numbers never compete."""
    text = response.rstrip().removesuffix("<end_of_turn>").rstrip().removesuffix("</reasoning>").rstrip()
    opens = list(OPEN.finditer(text))
    closes = list(CLOSE.finditer(text))
    if len(opens) > 1 or len(closes) > 1:
        return Parsed(None, "multiple")
    if opens:
        end = closes[0].start() if closes else len(text)
        if end < opens[0].end() or (closes and not CLOSE_TAIL.fullmatch(text[closes[0].end() :])):
            return Parsed(None, "ambiguous")
        return Parsed(integer(text[opens[0].end() : end].strip()), "tag" if closes else "open-tag")
    if closes:
        if not CLOSE_TAIL.fullmatch(text[closes[0].end() :]):
            return Parsed(None, "ambiguous")
        text = text[: closes[0].start()].strip()
    boxes = list(BOX.finditer(text))
    if boxes:
        field, tail = _box(text, boxes[-1].end())
        if field is None or not CLOSE_TAIL.fullmatch(tail):
            return Parsed(None, "nonfinal-box")
        if len(boxes) > 1:
            prev, between = _box(text, boxes[-2].end())
            if prev is None or re.match(
                r"(?:\s|\$|[,;/]|\\[)\]])*(?:or\b|and\b|\\text\{|\\boxed|\\fbox)", between, re.I
            ):
                return Parsed(None, "multiple")
        return Parsed(integer(field), "box")
    if not text:
        return Parsed(None, "empty")
    line = text.splitlines()[-1].strip().removeprefix("**").removesuffix("**").strip()
    if m := FINAL.search(line[-256:]):
        return Parsed(integer(m.group(1).strip().strip("*").strip()), "explicit")
    # Accept an isolated final literal. Do not search for the last digits of arbitrary prose.
    if re.fullmatch(r"[ $*+\-0-9.,\s\\()\[\]\N{MINUS SIGN}]{1,96}", line):
        return Parsed(integer(line), "standalone")
    return Parsed(None, "missing")


def grade(response, label):
    if not isinstance(label, str) or not re.fullmatch(r"-?[0-9]{1,64}", label):
        raise ValueError("Expected an integer key")
    result = extract(response)
    return result.value, float(result.value == int(label))


async def exact_reward(args, sample, **kwargs):
    # Sampling stops only at end of turn or the cap. A cut-off derivation cannot claim a result.
    if sample.status == sample.Status.TRUNCATED:
        return 0.0
    return grade(sample.response, sample.label)[1]
