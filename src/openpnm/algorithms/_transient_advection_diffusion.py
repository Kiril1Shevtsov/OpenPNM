import logging
from openpnm.algorithms import TransientReactiveTransport, AdvectionDiffusion
from openpnm.integrators import ScipyRK45
from openpnm.utils import Docorator


__all__ = ['TransientAdvectionDiffusion']


docstr = Docorator()
logger = logging.getLogger(__name__)


@docstr.dedent
class TransientAdvectionDiffusionSettings:
    r"""
    Parameters
    ----------
    %(AdvectionDiffusionSettings.parameters)s
    %(TransientReactiveTransportSettings.parameters)s

    """


class TransientAdvectionDiffusion(TransientReactiveTransport,
                                  AdvectionDiffusion):
    r"""
    A subclass of Transport to perform steady and transient simulations
    of pure diffusion and advection-diffusion problems.
    """

    def __init__(self, name='trans_ad_?', **kwargs):
        super().__init__(name=name, **kwargs)
        self.settings._update(TransientAdvectionDiffusionSettings())

    def _build_run_rhs(self, integrator):
        # Only the built-in algorithm/integrator pair can assume there are
        # no client callbacks changing coefficients during this run.
        if (type(self) is not TransientAdvectionDiffusion
                or type(integrator) is not ScipyRK45
                or self.settings.variable_props
                or any(k.startswith('pore.source.') for k in self.keys())
                or self.iterative_props):
            return super()._build_run_rhs(integrator)

        # A is fixed within this solve. This is distinct from the setting
        # that caches the unmodified transport matrix between solves.
        self._pure_A = None
        self._update_A_and_b()
        A = self.A.tocsc()
        b = self.b
        V = self.network[self.settings['pore_volume']]

        def ode_func(t, y):
            self.x = y
            return (-A.dot(y) + b) / V

        return ode_func
