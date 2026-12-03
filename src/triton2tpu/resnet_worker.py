from .runtime_env import configure_backend
configure_backend()
from ._resnet.tpu_pipeline import main
main()
