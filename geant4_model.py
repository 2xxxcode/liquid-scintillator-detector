import argparse
import json

import geant4_pybind as g4
import numpy as np

try:
    from .model import Detector, isotropic_directions
except ImportError:
    from model import Detector, isotropic_directions


class Geometry(g4.G4VUserDetectorConstruction):
    def __init__(self, detector, scintillation):
        super().__init__()
        self.detector = detector
        self.scintillation = scintillation

    def Construct(self):
        detector = self.detector
        nist = g4.G4NistManager.Instance()
        scintillator = g4.G4Material("Pseudocumene", 0.876 * g4.g / g4.cm3, 2)
        scintillator.AddElement(nist.FindOrBuildElement("C"), 9)
        scintillator.AddElement(nist.FindOrBuildElement("H"), 12)
        energy = np.linspace(2, 4, 101)
        energies = g4.G4doubleVector(energy * g4.eV)
        properties = g4.G4MaterialPropertiesTable()
        properties.AddProperty("RINDEX", energies, g4.G4doubleVector([1.5] * len(energy)))
        properties.AddProperty("ABSLENGTH", energies, g4.G4doubleVector([8 * g4.m] * len(energy)))
        if self.scintillation:
            spectrum = np.exp(-0.5 * ((energy - 3.0) / 0.2) ** 2)
            properties.AddProperty("SCINTILLATIONCOMPONENT1", energies, g4.G4doubleVector(spectrum))
            properties.AddConstProperty("SCINTILLATIONYIELD", 10000 / g4.MeV)
            properties.AddConstProperty("SCINTILLATIONTIMECONSTANT1", 10 * g4.ns)
            properties.AddConstProperty("RESOLUTIONSCALE", 1.0)
        scintillator.SetMaterialPropertiesTable(properties)

        glass = nist.FindOrBuildMaterial("G4_Pyrex_Glass")
        glass_properties = g4.G4MaterialPropertiesTable()
        glass_properties.AddProperty("RINDEX", energies, g4.G4doubleVector([1.5] * len(energy)))
        glass.SetMaterialPropertiesTable(glass_properties)

        world_solid = g4.G4Box("World", 3 * g4.m, 3 * g4.m, 3 * g4.m)
        world_logic = g4.G4LogicalVolume(world_solid, nist.FindOrBuildMaterial("G4_Galactic"), "World")
        world = g4.G4PVPlacement(None, g4.G4ThreeVector(), world_logic, "World", None, False, 0)

        radius = detector.R * g4.m
        sphere = g4.G4Sphere("Scintillator", 0, radius, 0, 2 * np.pi, 0, np.pi)
        scint_logic = g4.G4LogicalVolume(sphere, scintillator, "Scintillator")
        g4.G4PVPlacement(None, g4.G4ThreeVector(), scint_logic, "Scintillator", world_logic, False, 0)

        pmt_radius = detector.r * g4.m
        half_length = 1 * g4.cm
        pmt = g4.G4Tubs("PMT", 0, pmt_radius, half_length, 0, 2 * np.pi)
        pmt_logic = g4.G4LogicalVolume(pmt, glass, "PMT")
        # Цилиндры целиком внутри сферы, их оси направлены по радиусу.
        center_radius = np.sqrt(radius**2 - pmt_radius**2) - half_length - 0.1 * g4.mm
        for i, normal in enumerate(detector.unit_centers):
            x, y, z = normal
            phi, theta = np.arctan2(y, x), np.arccos(z)
            rot = g4.G4RotationMatrix()
            rot.rotateY(float(theta))
            rot.rotateZ(float(phi))
            position = g4.G4ThreeVector(*(center_radius * normal))
            transform = g4.G4Transform3D(rot, position)
            g4.G4PVPlacement(transform, pmt_logic, "PMT", scint_logic, False, i, True)
        return world


class Primary(g4.G4VUserPrimaryGeneratorAction):
    def __init__(self, scintillation, position, rng):
        super().__init__()
        self.scintillation = scintillation
        self.rng = rng
        self.gun = g4.G4ParticleGun(1)
        table = g4.G4ParticleTable.GetParticleTable()
        self.gun.SetParticleDefinition(table.FindParticle("e-" if scintillation else "opticalphoton"))
        self.gun.SetParticleEnergy(2 * g4.MeV if scintillation else 3 * g4.eV)
        self.gun.SetParticlePosition(g4.G4ThreeVector(*(np.asarray(position) * g4.m)))

    def GeneratePrimaries(self, event):
        direction = isotropic_directions(1, self.rng)[0]
        self.gun.SetParticleMomentumDirection(g4.G4ThreeVector(*direction))
        if not self.scintillation:
            axis = np.array([0., 0., 1.]) if abs(direction[2]) < 0.9 else np.array([1., 0., 0.])
            u = np.cross(direction, axis)
            u /= np.linalg.norm(u)
            v = np.cross(direction, u)
            angle = self.rng.uniform(0, 2 * np.pi)
            polarization = np.cos(angle) * u + np.sin(angle) * v
            self.gun.SetParticlePolarization(g4.G4ThreeVector(*polarization))
        self.gun.GeneratePrimaryVertex(event)


class Event(g4.G4UserEventAction):
    def __init__(self, detector, rng):
        super().__init__()
        self.detector = detector
        self.rng = rng
        self.results = []

    def BeginOfEventAction(self, event):
        self.hits = np.zeros(self.detector.N, dtype=int)
        self.photons = 0
        self.scintillation_photons = 0
        self.edep = 0.0

    def EndOfEventAction(self, event):
        charge = self.detector.response.sample_total(self.hits, self.rng)
        self.results.append({"photons": self.photons, "scintillation": self.scintillation_photons,
                             "hits": self.hits.tolist(), "charge": charge.tolist(), "edep": self.edep})


class Tracking(g4.G4UserTrackingAction):
    def __init__(self, event):
        super().__init__()
        self.event = event

    def PreUserTrackingAction(self, track):
        if track.GetDefinition().GetParticleName() == "opticalphoton":
            self.event.photons += 1
            process = track.GetCreatorProcess()
            if process is not None and process.GetProcessName() == "Scintillation":
                self.event.scintillation_photons += 1


class Stepping(g4.G4UserSteppingAction):
    def __init__(self, event):
        super().__init__()
        self.event = event

    def UserSteppingAction(self, step):
        track = step.GetTrack()
        volume = track.GetVolume()
        if track.GetDefinition().GetParticleName() != "opticalphoton":
            if volume is not None and volume.GetName() == "Scintillator":
                self.event.edep += step.GetTotalEnergyDeposit() / g4.MeV
            return
        # Фотон регистрируется однократно при входе в стекло ФЭУ.
        next_volume = track.GetNextVolume()
        if volume is not None and volume.GetName() == "PMT":
            pmt = volume
        elif next_volume is not None and next_volume.GetName() == "PMT":
            pmt = next_volume
        else:
            return
        self.event.hits[pmt.GetCopyNo()] += 1
        track.SetTrackStatus(g4.G4TrackStatus.fStopAndKill)


def simulate(scintillation=False, events=1000, position=(0, 0, 0), seed=42):
    detector = Detector()
    rng = np.random.default_rng(seed)
    manager = g4.G4RunManager()
    geometry = Geometry(detector, scintillation)
    manager.SetUserInitialization(geometry)
    physics = g4.G4VModularPhysicsList()
    physics.RegisterPhysics(g4.G4EmStandardPhysics())
    physics.RegisterPhysics(g4.G4OpticalPhysics())
    manager.SetUserInitialization(physics)
    manager.SetVerboseLevel(0)
    manager.Initialize()
    primary = Primary(scintillation, position, rng)
    event = Event(detector, rng)
    tracking = Tracking(event)
    stepping = Stepping(event)
    manager.SetUserAction(primary)
    manager.SetUserAction(event)
    manager.SetUserAction(tracking)
    manager.SetUserAction(stepping)
    g4.G4Random.setTheSeed(seed)
    manager.BeamOn(events)
    return event.results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--electron", action="store_true")
    parser.add_argument("--events", type=int, default=1000)
    parser.add_argument("--position", type=float, nargs=3, default=(0, 0, 0))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    results = simulate(args.electron, args.events, args.position, args.seed)
    print("GEANT4_RESULTS=" + json.dumps(results))
