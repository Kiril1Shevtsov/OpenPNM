import numpy as np
import numpy.testing as nptest

import openpnm as op


class WaterTest:
    def setup_class(self):
        self.net = op.network.Cubic(shape=[5, 5, 5])
        self.phase = op.phase.Water(network=self.net)

    def test_generic_prop_with_temperature(self):
        T1 = 298.0
        T2 = 333.0
        vals = {
            'pore.viscosity':
                {
                    T1: 0.000893190947459112,
                    T2: 0.00046734380929754017,
                },
            'pore.density':
                {
                    T1: 996.9522269370573,
                    T2: 983.3169657125407,
                },
            'pore.thermal_conductivity':
                {
                    T1: 0.6104761069075901,
                    T2: 0.6500614873117142,
                },
            'pore.molar_density':
                {
                    T1: 55339.25794864455,
                    T2: 54582.3859364129,
                },
            'pore.surface_tension':
                {
                    T1: 0.07199532948823899,
                    T2: 0.06626423376953479,
                },
            'pore.vapor_pressure':
                {
                    T1: 3141.5138106412774,
                    T2: 19807.73931315231,
                },
        }
        for prop in vals.keys():
            print(f'Testing {prop}')
            self.phase['pore.temperature'] = T1
            self.phase.regenerate_models()
            val = self.phase[prop][0]
            nptest.assert_allclose(val, vals[prop][T1], rtol=1e-10)
            self.phase['pore.temperature'] = T2
            self.phase.regenerate_models()
            val = self.phase[prop][0]
            nptest.assert_allclose(val, vals[prop][T2], rtol=1e-10)

    def test_vapor_pressure_matches_iapws_verification_table(self):
        # IAPWS R7-97(2012), Table 35. Values are converted from MPa to Pa.
        network = op.network.Cubic(shape=[3, 1, 1])
        phase = op.phase.Water(network=network)
        phase['pore.temperature'] = [300, 500, 600]
        phase.regenerate_models(propnames=['pore.vapor_pressure'])
        nptest.assert_allclose(
            phase['pore.vapor_pressure'],
            [3536.58941, 2638897.76, 12344314.6],
            rtol=3e-9,
        )

    def test_vapor_pressure_saturation_limits(self):
        temperatures = [
            np.nextafter(273.15, -np.inf), 273.15, 273.16, 647.096,
            np.nextafter(647.096, np.inf), 650.17534844798, np.nan, np.inf,
        ]
        network = op.network.Cubic(shape=[len(temperatures), 1, 1])
        phase = op.phase.Water(network=network)
        phase['pore.temperature'] = temperatures
        with np.errstate(divide='raise', invalid='raise'):
            phase.regenerate_models(propnames=['pore.vapor_pressure'])
        pressure = phase['pore.vapor_pressure']
        # Section 8.2 lower endpoint, Eq. (9) triple point, Eq. (3) critical point.
        nptest.assert_allclose(pressure[1:4], [611.213, 611.657, 22064000.0], rtol=6e-7)
        nptest.assert_array_equal(
            np.isnan(pressure), [True, False, False, False, True, True, True, True],
        )

    def test_water_iapws_temperature_argument(self):
        network = op.network.Cubic(shape=[2, 1, 1])
        phase = op.phase.Water(network=network)
        phase['pore.custom_temperature'] = [300, 500]
        f = op.models.phase.vapor_pressure.water_iapws
        expected = [3536.58941, 2638897.76]
        nptest.assert_allclose(f(phase, T='pore.custom_temperature'), expected, rtol=3e-9)
        nptest.assert_allclose(f(phase, T=np.array([300, 500])), expected, rtol=3e-9)
        nptest.assert_allclose(f(phase, T=300), expected[0], rtol=3e-9)


if __name__ == '__main__':

    t = WaterTest()
    self = t
    t.setup_class()
    for item in t.__dir__():
        if item.startswith('test'):
            print(f"Running test: {item}")
            t.__getattribute__(item)()
