import unittest

from transcribe import Segment, format_timestamp, to_plain_text, to_srt


class FormatTimestampTests(unittest.TestCase):
    def test_zero(self):
        self.assertEqual(format_timestamp(0), "00:00:00,000")

    def test_milliseconds_and_minutes(self):
        self.assertEqual(format_timestamp(61.5), "00:01:01,500")

    def test_hours(self):
        self.assertEqual(format_timestamp(3725.042), "01:02:05,042")

    def test_negative_clamps_to_zero(self):
        self.assertEqual(format_timestamp(-3), "00:00:00,000")


class SrtTests(unittest.TestCase):
    def test_numbers_blocks_and_skips_empty(self):
        segs = [
            Segment(0.0, 2.5, " Hello there. "),
            Segment(2.5, 3.0, "   "),
            Segment(3.0, 5.25, "Second line"),
        ]
        expected = (
            "1\n00:00:00,000 --> 00:00:02,500\nHello there.\n"
            "\n"
            "2\n00:00:03,000 --> 00:00:05,250\nSecond line\n"
        )
        self.assertEqual(to_srt(segs), expected)


class PlainTextTests(unittest.TestCase):
    def test_one_line_per_segment(self):
        segs = [Segment(1.0, 2.0, "Hi"), Segment(65.0, 70.0, "Bye")]
        self.assertEqual(to_plain_text(segs), "[00:00:01] Hi\n[00:01:05] Bye\n")


if __name__ == "__main__":
    unittest.main()
