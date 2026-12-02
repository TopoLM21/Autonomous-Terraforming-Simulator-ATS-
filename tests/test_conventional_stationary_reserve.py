"""A waiting machine may defer its hypothetical return search, but not a real cut or tip."""
import numpy as np
import pytest

from ats.checkpoint import load_state, save_state
from tests.test_conventional_loading_progress import waiting_load, single_lane_exit


@pytest.mark.parametrize('trigger', ['deadline','fuel','expiry'])
def test_stationary_reserve_rechecked_on_threshold_and_after_reload(tmp_path, trigger):
    sim,fleet,_,truck=waiting_load()
    assert fleet._can_continue_shift(truck,1000.,commit=True)
    checked_at=truck.stationary_budget['time']
    state=tmp_path/'waiting.atsstate'
    save_state(state,sim)
    other=load_state(state).simulation
    for world in (sim,other):
        crew=world.conventional
        machine=crew.machines[1]
        estimate=machine.stationary_budget
        assert estimate['time']==checked_at
        # A real parked machine occupies this truck's home after the estimate
        # was prepared. No further work or movement is allowed by the estimate.
        crew.excavator.position[:]=machine.home
        previous=machine.position.copy()
        calls=crew.route_calculations
        world.time=estimate['time']+1
        assert crew._can_continue_shift(machine,1000.)
        assert crew.route_calculations==calls
        left=1000.
        if trigger=='expiry':
            world.time=estimate['time']+30
        elif trigger=='deadline':
            left=estimate['seconds']+5
        else:
            crew.fuel_stock_l+=machine.fuel_l-estimate['fuel']
            machine.fuel_l=estimate['fuel']
        assert not crew._can_continue_shift(machine,left)
        assert crew.route_calculations>calls
        assert 'выезда' in machine.reason
        assert machine.cargo_kg==30.
        np.testing.assert_array_equal(previous,machine.position)


def test_loaded_truck_without_safe_return_gets_no_bucket_or_repeated_dig_cycles():
    sim,fleet,excavator,truck=waiting_load(trucks=2)
    other=fleet.machines[2]
    home=other.position.copy()
    assert fleet._can_continue_shift(truck,1000.,commit=True)
    other.position[:]=truck.home
    other.retry_route_at=sim.time+600.
    excavator.next_advance_at=sim.time+600.
    excavator.timer=fleet.config.bucket_cycle_s*3
    mass=truck.cargo_kg
    sim.step()
    assert truck.cargo_kg==mass and truck.retry_route_at>sim.time
    assert 'выезда' in truck.reason
    fuel=excavator.fuel_l;timer=excavator.timer
    for _ in range(10):
        sim.step()
    assert excavator.fuel_l==fuel and excavator.timer==timer and truck.cargo_kg==mass
    other.position[:]=home
    for _ in range(40):
        sim.step()
        if truck.cargo_kg>mass:break
    assert truck.cargo_kg>mass


def test_warm_cooperative_budget_requires_fuel_for_the_withdrawing_truck(monkeypatch):
    _,fleet,excavator,truck=waiting_load()
    single_lane_exit(monkeypatch,fleet)
    assert fleet._return_budget(excavator,30.) is not None
    assert fleet._cached_cooperative_return(excavator) is not None
    fleet.fuel_stock_l+=truck.fuel_l
    truck.fuel_l=0.
    assert fleet._return_budget(excavator,30.) is None
