"""Tests for spoken-entity normalizers."""

import unittest

from voice_harness import entities


class DateParsingTests(unittest.TestCase):
    def test_spoken_month_day_year(self):
        candidate = entities.best_date("May fifth eighty-two")
        self.assertIsNotNone(candidate)
        self.assertEqual((candidate.month, candidate.day, candidate.year), (5, 5, 1982))

    def test_homophone_year(self):
        candidate = entities.best_date("May fifth nineteen eighty too")
        self.assertEqual((candidate.month, candidate.day, candidate.year), (5, 5, 1982))

    def test_separated_dates(self):
        for text in ("04/19/1991", "04-19-1991", "1991-04-19"):
            candidate = entities.best_date(text)
            self.assertIsNotNone(candidate, text)
            self.assertEqual((candidate.month, candidate.day, candidate.year), (4, 19, 1991), text)

    def test_day_precedes_month(self):
        candidate = entities.best_date("fifth of may eighty two")
        self.assertEqual((candidate.month, candidate.day, candidate.year), (5, 5, 1982))

    def test_compound_ordinal(self):
        candidate = entities.best_date("born November twenty third seventy nine")
        self.assertEqual((candidate.month, candidate.day, candidate.year), (11, 23, 1979))

    def test_digit_ordinal_suffix(self):
        for text, expected in (
            ("November 23rd, 79", (11, 23, 1979)),
            ("May 5th, 82", (5, 5, 1982)),
            ("February 14, 1990", (2, 14, 1990)),
        ):
            candidate = entities.best_date(text)
            self.assertIsNotNone(candidate, text)
            self.assertEqual(
                (candidate.month, candidate.day, candidate.year), expected, text
            )

    def test_spoken_numeric(self):
        candidate = entities.best_date("five five eighty two")
        self.assertEqual((candidate.month, candidate.day, candidate.year), (5, 5, 1982))

    def test_ambiguous_flags(self):
        candidate = entities.best_date("twelve five eighty-two")
        self.assertIsNotNone(candidate)
        self.assertTrue(candidate.ambiguous)

    def test_unparseable_returns_none(self):
        self.assertIsNone(entities.best_date("I don't remember"))


class AmountParsingTests(unittest.TestCase):
    def test_symbol(self):
        self.assertEqual(entities.best_amount_cents("$1,240.50"), 124050)

    def test_word_dollars(self):
        self.assertEqual(entities.best_amount_cents("fifty dollars"), 5000)

    def test_combined_words(self):
        self.assertEqual(
            entities.best_amount_cents(
                "one thousand two hundred forty dollars and fifty cents"
            ),
            124050,
        )

    def test_combined_numeric(self):
        self.assertEqual(entities.best_amount_cents("1240 dollars 50 cents"), 124050)


class CardDetectionTests(unittest.TestCase):
    def test_spoken_card(self):
        text = ("four one one one one one one one one one one one one one one one")
        cards = entities.parse_card_candidates(text)
        self.assertTrue(cards)
        self.assertEqual(cards[0].digits, "4111111111111111")
        self.assertTrue(cards[0].spoken)

    def test_digit_card(self):
        cards = entities.parse_card_candidates("my card is 4111 1111 1111 1111")
        self.assertTrue(cards)
        self.assertTrue(cards[0].luhn_valid)

    def test_no_card(self):
        self.assertEqual(entities.parse_card_candidates("no card here"), [])


class ProsodyTests(unittest.TestCase):
    def test_markdown_detected(self):
        self.assertTrue(entities.contains_markdown("- item one\n- item two"))

    def test_long_digit_string_flagged(self):
        self.assertTrue(entities.contains_unpronounceable("claim 9021031"))

    def test_clean_speech(self):
        text = "I can help with that, can you confirm your date of birth?"
        self.assertFalse(entities.contains_markdown(text))
        self.assertFalse(entities.contains_unpronounceable(text))


if __name__ == "__main__":
    unittest.main()
