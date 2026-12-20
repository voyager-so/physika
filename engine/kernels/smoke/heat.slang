// SPDX-License-Identifier: MIT OR Apache-2.0
// Volumetric heat capacity at 293 K in J/(m³ K). At constant pressure
// the carrier mass per cell varies inversely with absolute temperature.
static const float ambientCapacity=1200.;
float temperatureRise(float energyDensity, float kelvin) {
    return (energyDensity/ambientCapacity)*(kelvin/293.);
}
float sourceRise(float power, float kelvinPerSecond, float seconds, float kelvin) {
    // Prescribed K/s already includes division by the local capacity.
    return temperatureRise(power*seconds,kelvin)+kelvinPerSecond*seconds;
}
