/**
 * Continuous real-time sign-change state machine, temporal stability filter,
 * and hold-latch duplicate prevention for fingerspelling.
 *
 * Behavior:
 *  - Holding a pose (even with a brief 1-frame flicker) does NOT emit duplicates.
 *  - Switching to a different sign and holding it for `requiredFrames` replaces
 *    the current recognized letter and emits the new letter once.
 *  - Removing the hand (`hasHand: false`) clears the current display state to
 *    "Waiting for hand" and re-arms the latch so the same letter can be entered again.
 *  - Sustained low-confidence/ambiguous frames clear the display to "Uncertain sign"
 *    without emitting forced predictions.
 */

export class TemporalRecognizer {
  constructor(requiredFrames = 7, { uncertainClearFrames = 3 } = {}) {
    this.requiredFrames = Math.max(1, Math.min(30, Number(requiredFrames) || 7));
    this.uncertainClearFrames = Math.max(1, Number(uncertainClearFrames) || 3);
    this.candidateLabel = null;
    this.consecutiveCount = 0;
    this.latchedLabel = null;
    this.displayedLabel = null;
    this.uncertainCount = 0;
  }

  setRequiredFrames(n) {
    this.requiredFrames = Math.max(1, Math.min(30, Number(n) || 7));
  }

  reset() {
    this.candidateLabel = null;
    this.consecutiveCount = 0;
    this.latchedLabel = null;
    this.displayedLabel = null;
    this.uncertainCount = 0;
  }

  /**
   * Feed one frame classification result into the state machine.
   * Returns { status, displayedLabel, stableLabel, count, required, emitLetter, heldLocked }
   */
  update({ accepted, label, hasHand }) {
    if (!hasHand) {
      // Hand left frame -> clear current recognition and re-arm latch for repeated letters
      this.reset();
      return {
        status: "no_hand",
        displayedLabel: null,
        stableLabel: null,
        count: 0,
        required: this.requiredFrames,
        emitLetter: null,
        heldLocked: false,
      };
    }

    if (!accepted || !label) {
      // Reject weak/ambiguous frame without guessing
      this.candidateLabel = null;
      this.consecutiveCount = 0;
      this.uncertainCount += 1;

      if (this.displayedLabel && this.uncertainCount < this.uncertainClearFrames) {
        // Brief 1–2 frame wobble keeps current stable letter from flickering
        return {
          status: "recognized",
          displayedLabel: this.displayedLabel,
          stableLabel: this.displayedLabel,
          count: 0,
          required: this.requiredFrames,
          emitLetter: null,
          heldLocked: this.latchedLabel === this.displayedLabel,
        };
      }

      // Sustained uncertain/unsupported pose -> show Uncertain sign, keep latch armed
      this.displayedLabel = null;
      return {
        status: "uncertain",
        displayedLabel: null,
        stableLabel: null,
        count: 0,
        required: this.requiredFrames,
        emitLetter: null,
        heldLocked: false,
      };
    }

    // Valid accepted prediction for this frame
    this.uncertainCount = 0;
    if (label === this.candidateLabel) {
      this.consecutiveCount += 1;
    } else {
      this.candidateLabel = label;
      this.consecutiveCount = 1;
      // Do NOT clear `latchedLabel` here — a single noisy frame during a hold
      // must never cause the held letter to be emitted a second time.
    }

    if (this.consecutiveCount >= this.requiredFrames) {
      this.displayedLabel = label;
      if (this.latchedLabel === label) {
        return {
          status: "recognized",
          displayedLabel: label,
          stableLabel: label,
          count: this.requiredFrames,
          required: this.requiredFrames,
          emitLetter: null,
          heldLocked: true,
        };
      }
      this.latchedLabel = label;
      return {
        status: "recognized",
        displayedLabel: label,
        stableLabel: label,
        count: this.requiredFrames,
        required: this.requiredFrames,
        emitLetter: label,
        heldLocked: false,
      };
    }

    // Still stabilizing the candidate label
    if (this.displayedLabel) {
      return {
        status: "recognized",
        displayedLabel: this.displayedLabel,
        stableLabel: this.displayedLabel,
        count: this.consecutiveCount,
        required: this.requiredFrames,
        emitLetter: null,
        heldLocked: this.latchedLabel === this.displayedLabel && this.candidateLabel === this.displayedLabel,
      };
    }

    return {
      status: "detecting",
      displayedLabel: null,
      stableLabel: null,
      count: this.consecutiveCount,
      required: this.requiredFrames,
      emitLetter: null,
      heldLocked: false,
    };
  }
}
