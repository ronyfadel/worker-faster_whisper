"""Which diarization speaker talks during a time span."""
import bisect


class SpeakerTimeline:
    """
    Looks up which diarization speaker talks the most during a time span.
    Turns are sorted by start; a running max of turn ends lets each lookup
    stop scanning backwards as soon as no earlier turn can still overlap.
    """

    def __init__(self, turns):
        self.turns = turns
        self.starts = [start for start, _, _ in turns]
        self.max_ends = []
        running = float("-inf")
        for _, end, _ in turns:
            running = max(running, end)
            self.max_ends.append(running)

    def speaker_for(self, start, end):
        """
        Return the speaker overlapping [start, end] the most, or the nearest
        speaker when nothing overlaps (e.g. a word in a short pause).
        """
        if not self.turns:
            return None
        idx = bisect.bisect_left(self.starts, end)
        overlap = {}
        j = idx - 1
        while j >= 0 and self.max_ends[j] > start:
            turn_start, turn_end, speaker = self.turns[j]
            shared = min(end, turn_end) - max(start, turn_start)
            if shared > 0:
                overlap[speaker] = overlap.get(speaker, 0.0) + shared
            j -= 1
        if overlap:
            return max(overlap, key=overlap.get)

        nearest, best_gap = None, float("inf")
        for k in (idx - 1, idx):
            if 0 <= k < len(self.turns):
                turn_start, turn_end, speaker = self.turns[k]
                gap = max(turn_start - end, start - turn_end, 0.0)
                if gap < best_gap:
                    nearest, best_gap = speaker, gap
        return nearest
