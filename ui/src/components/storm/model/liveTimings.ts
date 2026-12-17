// The waits the live panel counts down. They were literals spread through the
// component; a named value says what the wait is for and keeps the two AI
// timeouts in step.

/** How long the "applied" flash stays over the slot that just landed. */
export const APPLIED_FLASH_MS = 2000;
/** A stalled LLM continuation gives up after this long. */
export const AI_TIMEOUT_MS = 30_000;
/** A successful AI status line returns to idle after this. */
export const AI_STATUS_OK_MS = 4000;
/** A failed AI status line stays up a little longer, so it can be read. */
export const AI_STATUS_ERR_MS = 5000;
/** The send button's "sent" flash. */
export const SEND_FLASH_MS = 1500;
/** A slot dial POSTs once it has been still this long. */
export const CONTROL_DEBOUNCE_MS = 150;
