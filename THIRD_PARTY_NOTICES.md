# Third-party notices for PRISM

## SciPy

The `FastDualSpline` class in [prism/models/misc/_methods.py](prism/models/misc/_methods.py)
adapts the [divided-difference coefficients](https://github.com/scipy/scipy/blob/0f1fd4a7268b813fa2b844ca6038e4dfdf90084a/scipy/interpolate/_bsplines.py#L2109-L2139)
and [spline matrices and boundary coefficients](https://github.com/scipy/scipy/blob/0f1fd4a7268b813fa2b844ca6038e4dfdf90084a/scipy/interpolate/_bsplines.py#L2281-L2327)
from SciPy 1.15.2. PRISM precomputes the matrices and caches the smoothed signals.

Copyright (c) 2001-2002 Enthought, Inc. 2003-2024, SciPy Developers.
All rights reserved.

The [included BSD 3-Clause license](licenses/SciPy-1.15.2.txt) reproduces
[SciPy's license](https://github.com/scipy/scipy/blob/0f1fd4a7268b813fa2b844ca6038e4dfdf90084a/LICENSE.txt).
Source redistributions must retain the copyright notice, conditions and disclaimer.
Binary redistributions must reproduce them in the documentation or other materials.
Endorsement or promotion using the names of the copyright holder or contributors
requires specific prior written permission.

## rPPG-Toolbox

In [scripts/core.py](scripts/core.py), `process_video` uses the frame averaging
from [POS_WANG.py](https://github.com/ubicomplab/rPPG-Toolbox/blob/b7500b848f84ad7f86e277b4612563b69f4f88f9/unsupervised_methods/methods/POS_WANG.py#L14-L20).
The `get_fft_hr` helper adapts the FFT peak selection from
[evaluation/post_process.py](https://github.com/ubicomplab/rPPG-Toolbox/blob/b7500b848f84ad7f86e277b4612563b69f4f88f9/evaluation/post_process.py#L35-L46).
PRISM makes the FFT length configurable and handles empty frequency bands.
The [detrending helper](prism/analysis/helpers.py) uses the same second-difference
penalty as [the toolbox detrending function](https://github.com/ubicomplab/rPPG-Toolbox/blob/b7500b848f84ad7f86e277b4612563b69f4f88f9/evaluation/post_process.py#L16-L29)
with a banded solver in place of the dense matrix inverse.

The [included Responsible Artificial Intelligence Source Code License, version 1.1](licenses/rPPG-Toolbox.txt)
reproduces the [rPPG-Toolbox license](https://github.com/ubicomplab/rPPG-Toolbox/blob/b7500b848f84ad7f86e277b4612563b69f4f88f9/LICENSE).
Its use restrictions apply to the covered code and its derivatives. See section 3
for the specific restrictions on surveillance, computer-generated media, health
care and criminal prediction. Anyone distributing a covered portion must include
the complete license, notify downstream users of the restrictions, require their
compliance and include the section 3.2 restrictions as enforceable terms in any
agreement governing use or distribution of the covered work or its derivatives.

## Institutional marks

The [Auton Lab logo](https://github.com/autonlab/autonlab.github.io/blob/cf3b94d9cda4d8f139eb63e563aca854591d385e/assets/images/auton_logo.png)
comes from Auton Lab's website. The [horizontal Carnegie Mellon University wordmark](https://github.com/OpenGlobe/policy-lab-playbook/blob/7d4ecc04727a4443147afb94cc954330ace6da11/images/roof/cmu-wordmark-horizontal-r.png)
is reproduced unchanged. See the [CMU wordmark guidelines](https://brand.cmu.edu/visual-identity/carnegie-mellon-trademarks/wordmarks).
The software terms grant no rights to these marks.

## Website font

The project page embeds the Latin subset of Inter. Its copyright notice and
SIL Open Font License 1.1 are included in [docs/index.html](docs/index.html).

## Separately installed packages

[pyproject.toml](pyproject.toml) specifies the supported versions of these direct
dependencies. The links below identify the licenses for the versions checked.
The build entry uses the minimum declared version of setuptools. The SciPy
version here is the runtime package. The adapted code above comes from 1.15.2.

| Package | Use | Version checked | Upstream license |
| --- | --- | --- | --- |
| setuptools | Build | 77.0.3 | [MIT](https://github.com/pypa/setuptools/blob/7c859e017368360ba66c8cc591279d8964c031bc/LICENSE) |
| Numba | Runtime | 0.68.1 | [BSD-2-Clause](https://github.com/numba/numba/blob/e304b091474599f89ed9f252700319985fa0c0ab/LICENSE) |
| NumPy | Runtime | 1.26.4 | [BSD-3-Clause](https://github.com/numpy/numpy/blob/9815c16f449e12915ef35a8255329ba26dacd5c0/LICENSE.txt) |
| pandas | Runtime | 2.3.3 | [BSD-3-Clause](https://github.com/pandas-dev/pandas/blob/9c8bc3e55188c8aff37207a74f1dd144980b8874/LICENSE) |
| PyYAML | Runtime | 6.0.4 | [MIT](https://github.com/yaml/pyyaml/blob/575f0e87bcc3b95f4df8da4aaddb0bef4e4553fc/LICENSE) |
| SciPy | Runtime | 1.17.1 | [BSD-3-Clause](https://github.com/scipy/scipy/blob/527eb7fd7953a1de068f94bf8b322f249b9405ae/LICENSE.txt) |
| tqdm | Runtime | 4.70.1 | [MPL-2.0 and MIT](https://github.com/tqdm/tqdm/blob/9cf5a12b1f955468a17f0ba3c59092b23e4258ac/LICENCE) |
| packaging | Tests | 26.4 | [Apache-2.0 or BSD-2-Clause](https://github.com/pypa/packaging/blob/19a13d0652ab358ac6be3f069a7fb2f1b304ac73/LICENSE) |
| pytest | Tests | 8.4.2 | [MIT](https://github.com/pytest-dev/pytest/blob/bfae4224fd554d3d7f2c277a4cc092b6ec6af3ae/LICENSE) |
| pytest-repeat | Tests | 0.9.4 | [MPL-2.0](https://github.com/pytest-dev/pytest-repeat/blob/a84eaa91965a00af03d8c3576e5b0f32114a06c8/LICENSE) |
