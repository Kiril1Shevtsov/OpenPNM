import numpy as np
import openpnm as op
import pytest
from skimage.morphology import ball, disk


class CubicTemplateTest:
    def setup_class(self):
        pass

    def teardown_class(self):
        pass

    def test_2D_template(self):
        net = op.network.CubicTemplate(template=disk(10), spacing=1)
        assert net.Np == 317
        assert net.Nt == 592

    def test_3D_template(self):
        net = op.network.CubicTemplate(template=ball(5), spacing=1)
        assert net.Np == 515
        assert net.Nt == 1302

    def test_labels(self):
        template = np.array(
            [[1, 1, 1, 1, 1],
             [1, 1, 0, 1, 1],
             [1, 1, 0, 0, 1],
             [1, 0, 0, 0, 1],
             [1, 1, 0, 1, 1]]
        )
        net = op.network.CubicTemplate(template=template, label_surface_pores=True)
        # Test "surface" label
        Ps_surf_desired = np.array([0, 1, 2, 3, 4, 5, 8, 9, 11, 12, 13, 14, 15, 16, 17])
        Ps_surf = net.pores("surface")
        np.testing.assert_allclose(Ps_surf, Ps_surf_desired)
        # Test "internal_surface" label
        Ps_int_surf_desired = np.array([6, 7, 10])
        Ps_int_surf = net.pores("internal_surface")
        np.testing.assert_allclose(Ps_int_surf, Ps_int_surf_desired)


@pytest.mark.parametrize("template, spacing", [
    (np.ones((12, 15), dtype=bool), [1.0, 2.0]),
    (ball(8), 0.4),
    (np.pad(np.ones((4, 4, 4), dtype=bool), 3) == 0, [0.7, 1.4, 2.3]),
    (np.ones((9, 10, 11), dtype=bool), [1.0, 1.0, 0.0]),
])
def test_surface_labels_match_full_tessellation(template, spacing):
    network = op.network.CubicTemplate(template, spacing=spacing, label_surface_pores=True)
    reference = op._skgraph.tools.find_surface_nodes(network)
    np.testing.assert_array_equal(network["pore.surface"], reference)
    dims = op._skgraph.tools.dimensionality(network).sum()
    max_neighbors = 6 if dims == 3 else 4
    degree = op._skgraph.queries.find_coordination(network)
    np.testing.assert_array_equal(network["pore.internal_surface"],
                                  (degree < max_neighbors) & ~reference)


def test_surface_labels_tessellate_only_boundary_pores(monkeypatch):
    from openpnm._skgraph.tools import _funcs

    n = 12
    template = np.ones((n, n, n), dtype=bool)
    delaunay = _funcs.Delaunay
    counts = []

    def record_count(points, **kwargs):
        counts.append(len(points))
        return delaunay(points, **kwargs)

    monkeypatch.setattr(_funcs, "Delaunay", record_count)
    network = op.network.CubicTemplate(template, label_surface_pores=True)
    shape = (n, n, n)
    expected = np.ones(shape, dtype=bool)
    expected[1:-1, 1:-1, 1:-1] = False
    np.testing.assert_array_equal(network["pore.surface"], expected.ravel())
    assert counts == [n ** 3 - (n - 2) ** 3 + n ** 3 // 10]


if __name__ == '__main__':

    t = CubicTemplateTest()
    t.setup_class()
    self = t
    for item in t.__dir__():
        if item.startswith('test'):
            print(f'Running test: {item}')
            t.__getattribute__(item)()
