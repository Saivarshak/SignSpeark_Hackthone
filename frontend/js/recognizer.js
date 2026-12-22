/**
 * Temporal stability filter, pose hold-latch (prevents repeated letters),
 * and simple fingerspelling word builder.
 */

export class TemporalRecognizer {
  constructor(requiredFrames = 7) {
    this.requiredFrames = Math.max(1, Number(requiredFrames) || 7);
    this.candidateLabel = null;
    this.consecutiveCount = 0;
    this.latchedLabel = null; // Prevents inserting same letter while pose is held
  }

  setRequiredFrames(n) {
    this.requiredFrames = Math.max(1, Math.min(30, Number(n) || 7));
  }

  reset() {
    this.candidateLabel = null;
    this.consecutiveCount = 0;
    this.latchedLabel = null;
  }

  /**
   * Feed one frame outcome into the stability tracker.
   * Returns { stableLabel, count, required, emitLetter, heldLocked }
   */
  update({ accepted, label, hasHand }) {
    if (!hasHand) {
      // Hand left frame -> clear stability and re-arm latch so duplicate letters can be signed again
      this.reset();
      return { stableLabel: null, count: 0, required: this.requiredFrames, emitLetter: null, heldLocked: false };
    }

    if (!accepted || !label) {
      // Low confidence / low margin resets consecutive count without guessing
      this.candidateLabel = null;
      this.consecutiveCount = 0;
      return { stableLabel: null, count: 0, required: this.requiredFrames, emitLetter: null, heldLocked: false };
    }

    if (label === this.candidateLabel) {
      this.consecutiveCount += 1;
    } else {
      this.candidateLabel = label;
      this.consecutiveCount = 1;
      // Moving cleanly to a different sign disengages previous letter latch
      if (this.latchedLabel && this.latchedLabel !== label) {
        this.latchedLabel = null;
      }
    }

    if (this.consecutiveCount >= this.requiredFrames) {
      if (this.latchedLabel === label) {
        return {
          stableLabel: label,
          count: this.requiredFrames,
          required: this.requiredFrames,
          emitLetter: null,
          heldLocked: true,
        };
      }
      this.latchedLabel = label;
      return {
        stableLabel: label,
        count: this.requiredFrames,
        required: this.requiredFrames,
        emitLetter: label,
        heldLocked: false,
      };
    }

    return {
      stableLabel: null,
      count: this.consecutiveCount,
      required: this.requiredFrames,
      emitLetter: null,
      heldLocked: false,
    };
  }
}
