/**
 * ASL Recommendation sorting, Practice Mode status helpers, and video brightness check.
 * Progress is persisted server-side in SQLite (/api/practice/progress & /api/practice/attempts).
 */

export function getLetterStatus(progress, letter) {
  const entry = progress && progress.letters ? progress.letters[letter] : null;
  if (!entry || entry.attempts === 0) return "unpracticed";
  if (entry.mastered) return "mastered";
  return "needs_practice";
}

/**
 * Recommendation priority:
 *   1. Unpracticed letters first (so learners cover the alphabet)
 *   2. Frequently confused letters next (highest failure / confusion count)
 *   3. Other letters needing practice
 *   4. Mastered letters last
 *   (Within each tier, static trained letters appear before untrained/motion-only.)
 */
export function sortAslRecommendations(alphabet, progress, trainedLabels = []) {
  const trainedSet = new Set((trainedLabels || []).map((l) => String(l).toUpperCase()));
  const lettersMap = (progress && progress.letters) || {};

  return [...alphabet].sort((a, b) => {
    const rank = (item) => {
      const entry = lettersMap[item.letter];
      if (!entry || entry.attempts === 0) return 0; // unpracticed first
      if (entry.mastered) return 3;
      if (entry.frequently_confused_with && entry.frequently_confused_with.length > 0) return 1; // frequently confused
      return 2; // practiced, not yet mastered
    };
    const rDiff = rank(a) - rank(b);
    if (rDiff !== 0) return rDiff;

    if (rank(a) === 1) {
      const aFails = (lettersMap[a.letter] && lettersMap[a.letter].failures) || 0;
      const bFails = (lettersMap[b.letter] && lettersMap[b.letter].failures) || 0;
      if (aFails !== bFails) return bFails - aFails;
    }

    // Prefer trained static letters over untrained/motion within same tier
    const aReady = !a.is_motion && trainedSet.has(a.letter) ? 0 : (a.is_motion ? 2 : 1);
    const bReady = !b.is_motion && trainedSet.has(b.letter) ? 0 : (b.is_motion ? 2 : 1);
    if (aReady !== bReady) return aReady - bReady;

    return a.letter.localeCompare(b.letter);
  });
}

let _probeCanvas = null;
/**
 * Measure average luminance (0..255) of the current video frame.
 */
export function measureVideoBrightness(videoEl) {
  if (!videoEl || videoEl.readyState < 2 || !videoEl.videoWidth) return null;
  if (!_probeCanvas) {
    _probeCanvas = document.createElement("canvas");
    _probeCanvas.width = 32;
    _probeCanvas.height = 24;
  }
  const ctx = _probeCanvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(videoEl, 0, 0, 32, 24);
  const data = ctx.getImageData(0, 0, 32, 24).data;
  let sum = 0;
  for (let i = 0; i < data.length; i += 4) {
    sum += 0.2126 * data[i] + 0.7152 * data[i + 1] + 0.0722 * data[i + 2];
  }
  return sum / (32 * 24);
}
