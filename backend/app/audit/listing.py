"""Map a store listing (StoreAppDetails) to the keyword engine's store fields."""

from app.fetchers.base import StoreAppDetails


def listing_fields(details: StoreAppDetails, *, subtitle: str | None = None) -> dict[str, str]:
    """The public listing text by store field key; empty fields are left out.

    Google Play: title, short description (the scraper's summary), full description. App Store: app name,
    subtitle (read from the listing page, decision 20) and description. The App Store keyword field and
    promotional text are not public.
    """
    if details.store == "play":
        values = {
            "title": details.title,
            "shortDescription": details.short_description,
            "fullDescription": details.description,
        }
    else:
        values = {"title": details.title, "subtitle": subtitle, "fullDescription": details.description}
    return {key: value.strip() for key, value in values.items() if value and value.strip()}
