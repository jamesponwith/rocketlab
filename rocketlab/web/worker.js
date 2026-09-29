// RocketLab physics engine running in the browser: Pyodide (CPython + NumPy + SciPy in WebAssembly)
// executes the unmodified rocketlab package. Messages: {id, fn, args} -> {id, ok, data|error}.
const PYODIDE = 'https://cdn.jsdelivr.net/pyodide/v0.28.2/full/';
importScripts(PYODIDE + 'pyodide.js');
const status = text => postMessage({type: 'status', text});
let ready = (async () => {
  status('Loading Python runtime…');
  const py = await loadPyodide({indexURL: PYODIDE});
  status('Loading NumPy and SciPy…');
  await py.loadPackage(['numpy', 'scipy']);
  status('Loading RocketLab physics and thermochemistry tables…');
  const files = await (await fetch('py/manifest.json')).json();
  await Promise.all(files.map(async f => {
    const buf = new Uint8Array(await (await fetch('py/' + f)).arrayBuffer());
    const path = '/home/pyodide/' + f;
    py.FS.mkdirTree(path.slice(0, path.lastIndexOf('/')));
    py.FS.writeFile(path, buf);
  }));
  py.runPython(`
import os, sys, json, warnings
os.environ["ROCKETLAB_CACHE"] = "/home/pyodide/cache"
sys.path.insert(0, "/home/pyodide")
warnings.filterwarnings("ignore")
from rocketlab import api as _rl
def _call(fn, args):
    return json.dumps(getattr(_rl, fn)(**json.loads(args)))
`);
  status('Warming up the equilibrium solver…');
  py.runPython(`_call("evaluate_json", json.dumps({"design": {}}))`);
  status('');
  return py;
})();

onmessage = async e => {
  const {id, fn, args} = e.data;
  try {
    const py = await ready;
    const out = py.globals.get('_call')(fn, JSON.stringify(args || {}));
    postMessage({id, ok: true, data: JSON.parse(out)});
  } catch (err) {
    postMessage({id, ok: false, error: String(err && err.message || err)});
  }
};
