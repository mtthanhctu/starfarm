from fastapi.templating import Jinja2Templates

templates = Jinja2Templates(directory="src/templates")

from src.version import VERSION  # noqa: E402

templates.env.globals["app_version"] = VERSION
