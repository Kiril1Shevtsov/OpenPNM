from unittest.mock import patch

import numpy as np
import openpnm as op
from numpy.testing import assert_allclose


class TransientAdvectionDiffusionTest:

    def setup_class(self):
        self.net = op.network.Cubic(shape=[4, 3, 1], spacing=1.0)
        self.net.add_model_collection(
            op.models.collections.geometry.spheres_and_cylinders)
        self.net.regenerate_models()
        self.phase = op.phase.Phase(network=self.net)
        self.phase['throat.diffusive_conductance'] = 1e-15
        self.phase['throat.hydraulic_conductance'] = 1e-15
        self.net['pore.volume'] = 1e-14
        self.sf = op.algorithms.StokesFlow(network=self.net, phase=self.phase)
        self.sf.settings._update({'quantity': 'pore.pressure',
                                  'conductance': 'throat.hydraulic_conductance'})
        self.sf.set_value_BC(pores=self.net.pores('right'), values=1)
        self.sf.set_value_BC(pores=self.net.pores('left'), values=0)
        self.sf.run()
        self.phase[self.sf.settings['quantity']] = self.sf.x
        mod = op.models.physics.ad_dif_conductance.ad_dif
        self.phase.add_model(propname='throat.ad_dif_conductance', model=mod,
                             s_scheme='powerlaw')
        self.phase.regenerate_models()

    def test_transient_advection_diffusion(self):
        ad = op.algorithms.TransientAdvectionDiffusion(network=self.net,
                                                       phase=self.phase)
        ad.settings._update({
            'quantity': 'pore.concentration',
            'conductance': 'throat.ad_dif_conductance',
            'diffusive_conductance': 'throat.diffusive_conductance',
            'hydraulic_conductance': 'throat.hydraulic_conductance',
            'pressure': 'pore.pressure'
        })
        ad.set_value_BC(pores=self.net.pores('right'), values=2)
        ad.set_value_BC(pores=self.net.pores('left'), values=0)
        ad.run(x0=0, tspan=(0, 1))
        desired = 0.55642
        actual = ad.x.mean()
        assert_allclose(actual, desired, rtol=1e-5)

    def test_constant_operator_assembled_once_per_run(self):
        net = op.network.Cubic(shape=[3, 1, 1])
        phase = op.phase.Phase(network=net)
        net['pore.volume'] = 1.0
        phase['pore.pressure'] = [2.0, 1.0, 0.0]
        phase['throat.hydraulic_conductance'] = 1.0
        phase['throat.diffusive_conductance'] = 0.1
        phase.add_model(propname='throat.ad_dif_conductance',
                        model=op.models.physics.ad_dif_conductance.ad_dif,
                        s_scheme='powerlaw')
        ad = op.algorithms.TransientAdvectionDiffusion(network=net, phase=phase)
        ad.set_value_BC(pores=[0], values=1.0)
        ad.set_outflow_BC(pores=[2])
        times = np.array([0.0, 0.2, 1.0, 2.0])
        integrator = op.integrators.ScipyRK45(atol=1e-12, rtol=1e-11)
        # The power-law conductance is purely upwind at this Peclet number.
        # With inlet c0 = 1, the pore equations are c1' = r(1-c1) and
        # c2' = r(c1-c2), with r = hydraulic flow / pore volume.
        for flow, volume in [(1.0, 1.0), (2.0, 0.5)]:
            phase['pore.pressure'] = flow * np.array([2.0, 1.0, 0.0])
            net['pore.volume'] = volume
            phase.regenerate_models()
            with patch.object(ad, '_update_A_and_b', wraps=ad._update_A_and_b) as assemble:
                ad.run(x0=0, tspan=(0, 2), saveat=times, integrator=integrator)
            assert assemble.call_count == 1
            rt = times * flow / volume
            expected = np.vstack([np.ones_like(rt), -np.expm1(-rt),
                                  1.0 - (1.0 + rt) * np.exp(-rt)])
            assert_allclose(ad.soln['pore.concentration'], expected,
                            rtol=1e-10, atol=1e-11)

    def test_solution_dependent_conductance_is_reassembled(self):
        net = op.network.Cubic(shape=[2, 1, 1])
        phase = op.phase.Phase(network=net)
        net['pore.volume'] = 1.0
        phase['throat.ad_dif_conductance'] = 1.0

        def conductance(phase, concentration='pore.concentration'):
            return 1.0 + phase[concentration][1]

        phase.add_model(propname='throat.ad_dif_conductance',
                        model=conductance, regen_mode='deferred')
        ad = op.algorithms.TransientAdvectionDiffusion(network=net, phase=phase)
        ad.set_value_BC(pores=[0], values=1.0)
        times = np.array([0.0, 0.2, 1.0, 2.0])
        integrator = op.integrators.ScipyRK45(atol=1e-12, rtol=1e-11)
        ad.run(x0=0, tspan=(0, 2), saveat=times, integrator=integrator)
        # c' = (1+c)(1-c), c(0) = 0.
        assert_allclose(ad.soln['pore.concentration'][1], np.tanh(times),
                        rtol=1e-10, atol=1e-11)

    def test_source_path_matches_reaction_diffusion_oracle(self):
        net = op.network.Cubic(shape=[2, 1, 1])
        phase = op.phase.Phase(network=net)
        net['pore.volume'] = 1.0
        phase['throat.ad_dif_conductance'] = 1.0
        phase['pore.decay.S1'] = -1.0
        phase['pore.decay.S2'] = 0.0
        ad = op.algorithms.TransientAdvectionDiffusion(network=net, phase=phase)
        ad.set_value_BC(pores=[0], values=1.0)
        ad.set_source(propname='pore.decay', pores=[1])
        times = np.array([0.0, 0.2, 1.0, 2.0])
        with patch.object(ad, '_update_A_and_b', wraps=ad._update_A_and_b) as assemble:
            ad.run(x0=0, tspan=(0, 2), saveat=times,
                   integrator=op.integrators.ScipyRK45(atol=1e-12, rtol=1e-11))
        assert assemble.call_count > 1
        # Inlet diffusion supplies (1-c), and the decay removes c.
        assert_allclose(ad.soln['pore.concentration'][1], -0.5 * np.expm1(-2 * times),
                        rtol=1e-10, atol=1e-11)

    def test_custom_integrator_keeps_dynamic_rhs(self):
        net = op.network.Cubic(shape=[2, 1, 1])
        phase = op.phase.Phase(network=net)
        net['pore.volume'] = 1.0
        phase['throat.ad_dif_conductance'] = 1.0
        ad = op.algorithms.TransientAdvectionDiffusion(network=net, phase=phase)
        ad.set_value_BC(pores=[0], values=1.0)

        class InspectingRK45(op.integrators.ScipyRK45):
            def solve(self, rhs, x0, tspan, saveat):
                assert_allclose(rhs(0, x0), [0, 1])
                phase['throat.ad_dif_conductance'] = 2.0
                assert_allclose(rhs(0, x0), [0, 2])
                return super().solve(rhs, x0, tspan, saveat)

        ad.run(x0=0, tspan=(0, 1), integrator=InspectingRK45())

    def teardown_class(self):
        ws = op.Workspace()
        ws.clear()


if __name__ == '__main__':

    t = TransientAdvectionDiffusionTest()
    t.setup_class()
    self = t
    for item in t.__dir__():
        if item.startswith('test'):
            print(f'Running test: {item}')
            t.__getattribute__(item)()
