"""Physical charging ports adapt to the existing shared solar bus."""
from dataclasses import dataclass
from types import SimpleNamespace
from .inventory import BatteryModule, ChargingSlot, Location as L


class ChargePort:
    def __init__(self, pack):
        self.pack=pack
        self.config=SimpleNamespace(battery=pack.capacity_j)

    @property
    def battery(self):return self.pack.energy_j

    @battery.setter
    def battery(self, value):self.pack.energy_j=value

    @property
    def charged_energy(self):return self.pack.charged_energy

    @charged_energy.setter
    def charged_energy(self, value):self.pack.charged_energy=value


class BatteryService:
    def __init__(self, logistics):
        self.world=logistics
        self.queue=[]
        self.ports=[]
        self.robot_swap=None
        self.drone_swaps={}
        self.drone_swap_count=0
        self.drone_swap_counts={}
        self.slots={}
        self._charge_before={}
        self._module_power={}
        slots=self.make_slots(logistics.inventory.select(BatteryModule))
        logistics.inventory.add_many(slots)
        self.slots.update((slot.module_id,slot) for slot in slots)
        self.after_charging()

    def make_slots(self, packs):
        w=self.world
        if not w.config.individual_chargers:return []
        return [ChargingSlot(f'charge_slot_{pack.id}',w.config.charger_slot_mass_kg,
                L.BASE_MOUNT,'EMPTY','base',position=tuple(w.sim.base.position),module_id=pack.id,
                rated_w=min(w.config.port_power_w,pack.max_charge_w))
                for pack in packs if pack.compatibility!='base']

    @property
    def capacity(self):
        return len(self.slots) if self.world.config.individual_chargers else self.world.config.charger_ports

    def ready(self, compatibility, location=L.BASE_STORAGE, minimum_soc=.999999):
        packs=self.world.inventory.select(BatteryModule) if compatibility=='base' else self.modules()
        return [b for b in packs if b.location==location
                if not self.world.battery_platforms or location!=L.BASE_STORAGE or self.world.battery_platforms.service_ready(module_id=b.id) and b.id not in self.world.battery_platforms.returns
                if b.compatibility==compatibility and b.soc>=minimum_soc and not b.reserved_by]

    def modules(self):
        """Spare/mobile packs only; the base accumulator uses the shared bus."""
        w=self.world;inv=w.inventory
        if w.config.individual_chargers:return [inv.items[id] for id in self.slots]
        key=(id(inv.items),len(inv.items))
        if getattr(self,'_module_key',None)!=key:
            self._module_key=key;self._modules=[b for b in inv.select(BatteryModule) if b.compatibility!='base']
        return self._modules

    def generate_jobs(self):
        for e in self.world.excavators:
            with self.world.robot_context(e):self._generate_robot_jobs()

    def _generate_robot_jobs(self):
        w=self.world;e=w.excavator;c=w.config
        if e is None:return
        capacity=e.capacity(w.inventory)
        # Conservative delivery lead time: round trip, side dock, charge queue.
        distance=float(((e.position[:2]-w.sim.base.position[:2])**2).sum()**.5)
        lead=2*distance/min(d.config.loaded_speed for d in w.sim.drones)+2*c.battery_swap_seconds+90.
        threshold=capacity*c.excavator_reserve+c.digging_power_w*lead
        required=getattr(e,'regional_energy_required',0.)
        due=e.energy(w.inventory)<=max(threshold,required) or len(e.battery_ids)<c.excavator_battery_slots
        if w.batch_enabled and not w.courier_active:
            due=(len(e.battery_ids)<c.excavator_battery_slots or
                 e.energy(w.inventory)<max(capacity*c.courier_low_soc,required) or e.state.value=='LOW_BATTERY')
        if due:
            rack=[b for b in self.ready('excavator',L.WORKSITE_RACK) if w.owns_rack(b,e)]
            incoming=[j for j in w.jobs if j.kind=='DELIVER_EXCAVATOR_BATTERY' and j.status in ('QUEUED','ACTIVE') and getattr(j,'excavator_serial',1)==e.serial]
            needed=c.excavator_battery_slots-len(rack)-len(incoming)
            for b in self.ready('excavator')[:max(0,needed)]:
                w.new_job('DELIVER_EXCAVATOR_BATTERY',b,b.position,w.rack,1)
        for b in w.inventory.select(BatteryModule,L.WORKSITE_RACK):
            if w.owns_rack(b,e) and b.compatibility=='excavator' and (b.state=='AWAITING_PICKUP' or
                    b.state=='STORED_READY' and b.soc<.999999):
                if w.battery_platforms and not w.battery_platforms.service_ready(module_id=b.id):continue
                destination=w.battery_platforms.receiving_position(b.id) if w.battery_platforms else w.sim.base.position
                w.new_job('RECOVER_EMPTY_EXCAVATOR_BATTERY',b,b.position,destination,2)

    def charging(self):
        w=self.world;inv=w.inventory;c=w.config
        modules=self.modules()
        eligible=[]
        for b in modules:
            if b.location not in (L.BASE_STORAGE,L.BASE_CHARGER) or b.reserved_by or b.soc>=1-1e-12:continue
            if w.battery_platforms and b.id in w.battery_platforms.returns:continue
            if w.battery_platforms and not w.battery_platforms.service_ready(module_id=b.id):continue
            eligible.append(b.id)
        # Keep FIFO across newly freed/filled ports. Set membership avoids
        # comparing every charging module with the entire queue each second.
        eligible_ids=set(eligible)
        queued=set(self.queue)
        self.queue[:]=[id for id in self.queue if id in eligible_ids]
        self.queue.extend(id for id in eligible if id not in queued)
        self.ports=list(self.queue) if c.individual_chargers else self.queue[:c.charger_ports]
        if c.individual_chargers and any(id not in self.slots for id in self.ports):
            raise ValueError('Battery has no assigned physical charging slot')
        self._charge_before={id:inv.items[id].charged_energy for id in self.ports}
        self._module_power={}
        for slot in self.slots.values():slot.input_power_w=0.
        connected=eligible_ids if c.individual_chargers else set(self.ports)
        for b in modules:
            if b.location==L.BASE_CHARGER and b.id not in connected:
                b.location=L.BASE_STORAGE;b.state='QUEUED_FOR_CHARGE'
        if not self.ports:return []
        consumers=[]
        budgets={}
        if w.battery_platforms:
            p=w.battery_platforms
            budgets={id:p.settings['service_bus_kw']*1000-(p.settings['handling_w'] if id in p.handlers else 0.) for id in p.carriers}
            for d in w.sim.drones:
                if d.docked and d.charge_requested and d.serial not in self.drone_swaps:
                    id=p.dock_carrier(d.slot)
                    if id in budgets:budgets[id]-=min(w.sim.base.config.charge_power,sum(inv.items[key].max_charge_w for key in d.battery_ids))
        adapters=getattr(self,'_adapters',None)
        if adapters is None:self._adapters=adapters={}
        for id in self.ports:
            b=inv.items[id]
            if b.location!=L.DRONE_MOUNT:b.location=L.BASE_CHARGER
            b.state='CHARGING'
            port=adapters.get(id)
            if port is None or port.pack is not b:adapters[id]=port=ChargePort(b)
            port.config.battery=b.capacity_j
            power=min(c.port_power_w,b.max_charge_w)
            if w.battery_platforms:
                id=w.battery_platforms.bindings[b.id]['platform_id'];power=max(0.,min(power,budgets[id]));budgets[id]-=power
            consumers.append((port,power))
        return consumers

    def after_charging(self,*,update_slots=True):
        w=self.world
        self._module_power={id:max(0.,w.inventory.items[id].charged_energy-before)/w.sim.base.config.charge_efficiency
                            for id,before in self._charge_before.items()}
        for b in self.modules():
            if b.state=='CHARGING' and b.soc>=1-1e-12:
                b.state='INSTALLED' if b.location==L.DRONE_MOUNT else 'STORED_READY'
                if b.location==L.BASE_CHARGER:b.location=L.BASE_STORAGE
        if update_slots:self.update_slot_states()

    def update_slot_states(self):
        w=self.world
        for id,slot in self.slots.items():
            pack=w.inventory.items[id]
            slot.input_power_w=self._module_power.get(id,0.)
            slot.state=('EMPTY' if pack.location not in (L.BASE_STORAGE,L.BASE_CHARGER) else
                        'RESERVED' if pack.reserved_by else 'FULL' if pack.soc>=1-1e-12 else
                        'CHARGING' if slot.input_power_w>0 else 'WAITING_POWER')

    def tick_robot_swap(self):
        w=self.world
        if self.robot_swap is not None:
            targets=[w.robot(self.robot_swap.get('excavator_serial',1))]
        else:targets=sorted(w.excavators,key=lambda e:(e.energy(w.inventory)/max(e.capacity(w.inventory),1.),e.serial))
        for e in targets:
            with w.robot_context(e):self._tick_robot_swap()
            if self.robot_swap is not None:break

    def _tick_robot_swap(self):
        from .excavator import ExcavatorState as ES
        w=self.world;e=w.excavator;c=w.config;inv=w.inventory
        if e is None:return
        if self.robot_swap is None:
            ready=[b for b in self.ready('excavator',L.WORKSITE_RACK,minimum_soc=.5 if not e.battery_ids else .999999) if w.owns_rack(b,e)]
            if (len(ready)>=c.excavator_battery_slots and e.bucket_kg==0 and e.active_container is None
                    and (e.energy(inv)<max(e.capacity(inv)*.5,getattr(e,'regional_energy_required',0.)) or len(e.battery_ids)<c.excavator_battery_slots)):
                ids=[b.id for b in ready[:c.excavator_battery_slots]]
                if inv.reserve(ids+e.battery_ids,'excavator_swap'):
                    self.robot_swap={'ids':ids,'index':0,'elapsed':0.}
                    if len(w.excavators)>1:self.robot_swap['excavator_serial']=e.serial
                    e.state=ES.SWAPPING_BATTERIES;e.reason='SIDE_DOCK_SEQUENTIAL_SWAP'
                    e.supports=True
        if self.robot_swap is None:return
        if not e.consume(c.idle_power_w,inv,control=True):
            # A physically delivered pack powers the side dock through its
            # service connector. No mining is possible from the control buffer.
            pack=inv.items[self.robot_swap['ids'][self.robot_swap['index']]]
            if pack.energy_j<c.idle_power_w:
                e.state=ES.LOW_BATTERY;e.reason='DOCK_POWER_UNAVAILABLE';return
            pack.energy_j-=c.idle_power_w;e.consumed_j+=c.idle_power_w
        swap=self.robot_swap;swap['elapsed']+=1.
        if swap['elapsed']<c.battery_swap_seconds:return
        index=swap['index'];new=inv.items[swap['ids'][index]]
        if index<len(e.battery_ids):
            old=inv.items[e.battery_ids[index]]
            inv.move(old.id,L.WORKSITE_RACK,e.id,e.position,'AWAITING_PICKUP','excavator_swap')
            e.battery_ids[index]=new.id
        else:e.battery_ids.append(new.id)
        inv.move(new.id,L.EXCAVATOR_SLOT,e.id,e.position,'INSTALLED','excavator_swap')
        new.swaps+=1;swap['index']+=1;swap['elapsed']=0.
        w.sim.event(f'Боковой док: установлен {new.id}')
        if swap['index']>=len(swap['ids']):
            inv.release('excavator_swap');self.robot_swap=None
            e.swaps+=1;e.state=ES.IDLE;e.reason='';e.elapsed=0.
            w.progress_at=w.sim.time

    def tick_drone_swaps(self):
        from .drone import DroneState as DS
        w=self.world;c=w.config;inv=w.inventory
        if not c.swap_station or c.inverter_power_w<200.:return
        for d in w.sim.drones:
            if not d.docked or not d.charge_requested and d.serial not in self.drone_swaps:continue
            if not w.dock_service_ready(d.slot,continuing=d.serial in self.drone_swaps):continue
            owner=f'drone_swap_{d.serial}'
            if d.serial not in self.drone_swaps:
                if w.sim.relocation_pending is not None or d.identifier in w.recall_ids:continue
                mounted=[inv.items[id] for id in d.battery_ids]
                ids=[]
                for old in mounted:
                    ready=self.ready(old.compatibility)
                    if w.battery_platforms:
                        import numpy as np
                        ready.sort(key=lambda b:(float(np.linalg.norm(np.asarray(b.position)-d.position)),b.id))
                    match=next((b for b in ready if b.id not in ids and b.capacity_j==old.capacity_j and b.mass_kg==old.mass_kg),None)
                    if match is None:break
                    ids.append(match.id)
                if len(ids)==len(mounted) and inv.reserve(ids+d.battery_ids,owner):
                    self.drone_swaps[d.serial]={'ids':ids,'old_ids':list(d.battery_ids),'elapsed':0.}
                    if w.battery_platforms:
                        if not all(w.battery_platforms.service_ready(module_id=id) for id in [*ids,*d.battery_ids]):
                            inv.release(owner);del self.drone_swaps[d.serial];continue
                        if not w.battery_platforms.acquire(owner,d.slot,[*ids,*d.battery_ids]):
                            inv.release(owner);del self.drone_swaps[d.serial];continue
                        self.drone_swaps[d.serial].update(phase='FETCH',cancelled=False)
                        self._handling_leg(d,self.drone_swaps[d.serial],'FETCH')
                    w.sim.drone_event(d,f'смена батарей: {", ".join(d.battery_ids)} → {", ".join(ids)}; {c.drone_swap_seconds:g} с')
            swap=self.drone_swaps.get(d.serial)
            if swap is None:continue
            d.state=DS.SWAPPING_BATTERIES
            if w.battery_platforms:
                self._physical_drone_swap(d,swap,owner);continue
            # Mechanical dock uses finite base energy, separately from charging.
            power=200.
            if not w.use_station(power):continue
            swap['elapsed']+=1.
            if swap['elapsed']<c.drone_swap_seconds:continue
            for id in d.battery_ids:
                inv.move(id,L.BASE_STORAGE,'base',w.sim.base.position,'QUEUED_FOR_CHARGE',owner)
            for id in swap['ids']:
                inv.move(id,L.DRONE_MOUNT,f'drone_{d.serial}',d.position,'INSTALLED',owner)
                inv.items[id].swaps+=1
            d.battery_ids=swap['ids'];d.battery=sum(inv.items[id].energy_j for id in d.battery_ids)
            d.charge_requested=False;d.charge_cycles+=1;d.state=DS.DOCKED
            inv.release(owner);del self.drone_swaps[d.serial];self.drone_swap_count+=1
            self.drone_swap_counts[d.serial]=self.drone_swap_counts.get(d.serial,0)+1
            w.sim.drone_event(d,'роботизированная смена батарей завершена')
            w.progress_at=w.sim.time

    def _handling_leg(self,d,swap,phase):
        """Powered transfer carriage between fixed rack mounts and exchange bay."""
        import math
        import numpy as np
        w=self.world;p=w.battery_platforms.settings;inv=w.inventory;owner=f'drone_swap_{d.serial}'
        ids=swap['ids'] if phase in ('FETCH','ABORT') else swap['old_ids']
        swap.update(phase=phase,elapsed=0.,starts={id:list(inv.items[id].position) for id in ids})
        targets={id:(d.position.tolist() if phase=='FETCH' else w.battery_platforms.slot_position(id).tolist()) for id in ids}
        swap['targets']=targets
        swap['paths']={id:w.battery_platforms.handling_path(swap['starts'][id],targets[id]) for id in ids}
        segments={id:np.diff(np.asarray(path),axis=0) for id,path in swap['paths'].items()}
        distance=max((float(np.linalg.norm(v,axis=1).sum()) for v in segments.values()),default=0.)
        swap['duration']=max(p['handling_min_seconds'],math.ceil(distance/p['handling_speed_m_s']))
        swap['handling_j']=sum(inv.items[id].mass_kg*(9.80665*(float(np.maximum(v[:,2],0).sum())+.1*float(np.linalg.norm(v[:,:2],axis=1).sum()))+p['handling_speed_m_s']**2)/.8 for id,v in segments.items())
        for id in ids:inv.move(id,L.IN_TRANSFER,f'station_transfer_{d.serial}',inv.items[id].position,'BATTERY_HANDLING',owner)

    def _physical_drone_swap(self,d,swap,owner):
        import numpy as np
        from .drone import DroneState as DS
        w=self.world;inv=w.inventory;phase=swap['phase'];p=w.battery_platforms.settings
        if swap.get('cancelled') and phase=='FETCH':
            self._handling_leg(d,swap,'ABORT');phase='ABORT'
        power=200. if phase=='SWAP' else p['handling_w']+swap['handling_j']/swap['duration']
        if not w.use_station(power):
            w.wait_reasons[d.identifier]='Нет питания механизма замены батарей';return
        swap['elapsed']+=1.
        duration=w.config.drone_swap_seconds if phase=='SWAP' else swap['duration']
        if phase!='SWAP':
            from .battery_platforms import path_position
            for id,start in swap['starts'].items():
                inv.items[id].position=tuple(path_position(swap['paths'][id],min(1.,swap['elapsed']/duration)))
        if swap['elapsed']<duration:return
        if phase=='FETCH':swap.update(phase='SWAP',elapsed=0.);return
        if phase=='SWAP':
            for id in swap['old_ids']:inv.move(id,L.IN_TRANSFER,f'station_transfer_{d.serial}',d.position,'BATTERY_HANDLING',owner)
            for id in swap['ids']:
                inv.move(id,L.DRONE_MOUNT,f'drone_{d.serial}',d.position,'INSTALLED',owner);inv.items[id].swaps+=1
            d.battery_ids=list(swap['ids']);d.battery=sum(inv.items[id].energy_j for id in d.battery_ids);d.charge_cycles+=1
            self._handling_leg(d,swap,'RETURN');return
        ids=swap['ids'] if phase=='ABORT' else swap['old_ids']
        for id in ids:inv.move(id,L.BASE_STORAGE,'base',w.battery_platforms.slot_position(id),'STORED_READY' if inv.items[id].soc>=1-1e-12 else 'QUEUED_FOR_CHARGE',owner)
        inv.release(owner);del self.drone_swaps[d.serial];d.state=DS.DOCKED
        w.battery_platforms.release(owner)
        if phase!='ABORT':
            d.charge_requested=False;self.drone_swap_count+=1;self.drone_swap_counts[d.serial]=self.drone_swap_counts.get(d.serial,0)+1
        w.progress_at=w.sim.time
        w.sim.drone_event(d,'Замена завершена; отработанные модули закреплены в зарядных гнёздах' if phase!='ABORT' else 'Замена отменена; модули возвращены в шкаф')

    def cancel_drone_swap(self,serial):
        swap=self.drone_swaps.get(serial)
        if swap is None:return False
        if self.world.battery_platforms:
            swap['cancelled']=True
            if swap['phase']=='SWAP':self._handling_leg(next(d for d in self.world.sim.drones if d.serial==serial),swap,'ABORT')
        else:
            self.drone_swaps.pop(serial);self.world.inventory.release(f'drone_swap_{serial}')
        return True

    def slot_snapshot(self):
        inv=self.world.inventory
        if self.world.config.individual_chargers:
            return [dict(id=slot.id,module_id=id,state=slot.state,location=inv.items[id].location.value,
                         soc=inv.items[id].soc,rated_w=slot.rated_w,input_power_w=slot.input_power_w)
                    for id,slot in self.slots.items()]
        return [dict(id=f'shared_charge_slot_{i+1}',module_id=id or '',
                     state='CHARGING' if id and self._module_power.get(id,0)>0 else 'WAITING_POWER' if id else 'EMPTY',
                     location=inv.items[id].location.value if id else '',soc=inv.items[id].soc if id else 0.,
                     rated_w=self.world.config.port_power_w,input_power_w=self._module_power.get(id,0.))
                for i in range(self.capacity) for id in [self.ports[i] if i<len(self.ports) else None]]

    def snapshot(self, *, include_slots=False):
        report=dict(ports=list(self.ports),queue=[] if self.world.config.individual_chargers else list(self.queue),
                    mode='individual' if self.world.config.individual_chargers else 'shared',
                    capacity=self.capacity,module_input_power_w=sum(self._module_power.values()),
                    robot_swap=dict(self.robot_swap) if self.robot_swap else None,
                    drone_swaps={serial:dict(swap,remaining_seconds=max(0.,self.world.config.drone_swap_seconds-swap['elapsed']))
                                 for serial,swap in self.drone_swaps.items()},drone_swap_count=self.drone_swap_count,drone_swap_counts=dict(self.drone_swap_counts),
                    dock_charging_drones=[d.serial for d in self.world.sim.drones
                                         if d.docked and d.charge_requested and d.serial not in self.drone_swaps])
        if include_slots:report['slots']=self.slot_snapshot()
        return report
