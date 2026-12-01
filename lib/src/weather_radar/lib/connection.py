"""The User-Agent the app sends on its NOAA downloads (NBM on S3, NAQFC on NOMADS)."""
import logging
import os

logger = logging.getLogger(__name__)


# --- NOAA User-Agent --------------------------------------------------------
# NOAA hosts like a User-Agent that identifies the application and includes a
# contact (website/email), so they can reach you about abusive or broken usage. We build it from env so a self-hosted deployment sets its OWN contact
# rather than shipping the author's:
#
#   NOAA_USER_AGENT   full override — if set, used verbatim (highest priority).
#   WR_APP_NAME       app identifier (default "weather-radar").
#   WR_CONTACT_EMAIL  contact email; when set, appended as "<app> (<email>)".
#
# With no contact configured we still send a valid UA (so requests aren't
# blocked) but log a one-time warning, since NOAA recommends a reachable
# contact.

_DEFAULT_APP_NAME = "weather-radar"
_ua_warned = False


def noaa_user_agent(warn=True):
    """Return the User-Agent string to send on NOAA downloads.

    Order of precedence: NOAA_USER_AGENT (verbatim) > "<WR_APP_NAME>
    (<WR_CONTACT_EMAIL>)" > bare "<WR_APP_NAME>". See the module note above.

    `warn` (default True) controls the one-time "no contact configured"
    warning. The GRIB sources (NBM on S3, NAQFC on NOMADS) reuse this helper for
    a consistent UA string but their hosts don't require a contact, so they pass
    warn=False.
    """
    global _ua_warned
    override = os.environ.get("NOAA_USER_AGENT")
    if override and override.strip():
        return override.strip()
    app = (os.environ.get("WR_APP_NAME") or _DEFAULT_APP_NAME).strip()
    email = (os.environ.get("WR_CONTACT_EMAIL") or "").strip()
    if email:
        return f"{app} ({email})"
    if warn and not _ua_warned:
        logger.warning(
            "No NOAA contact configured: set WR_CONTACT_EMAIL (or "
            "NOAA_USER_AGENT) so NOAA can reach you. Sending a "
            "bare User-Agent %r.", app,
        )
        _ua_warned = True
    return app
