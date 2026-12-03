"""Regression: keep the venv interpreter path, rather than resolving its symlink."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent/"src"))
from triton2tpu.api import start


class InterpreterPathTest(unittest.TestCase):
    def test_backend_venv_symlink_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            interpreter=root/"backend/bin/python"
            interpreter.parent.mkdir(parents=True)
            interpreter.symlink_to(sys.executable)
            with patch("triton2tpu.api.native_tool",return_value=sys.executable):
                _,request,_=start(root/"output","kernel",interpreter,None)
            self.assertEqual(request["backend_python"],str(interpreter.absolute()))
            self.assertNotEqual(request["backend_python"],str(interpreter.resolve()))


if __name__=="__main__":unittest.main()
