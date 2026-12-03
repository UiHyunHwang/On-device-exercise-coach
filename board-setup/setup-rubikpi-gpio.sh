#!/usr/bin/env bash
set -euo pipefail

expected_model="Thundercomm, Inc. RUBIK Pi 3"
actual_model="$(tr -d '\0' </proc/device-tree/model 2>/dev/null || true)"

if [[ "$actual_model" != "$expected_model" ]]; then
  printf 'Unsupported board: %s\n' "${actual_model:-unknown}" >&2
  exit 1
fi

if [[ "$(id -u)" -ne 0 ]]; then
  exec sudo -- "$0" "$@"
fi

target_user="${SUDO_USER:-ubuntu}"
if ! id "$target_user" >/dev/null 2>&1; then
  printf 'User does not exist: %s\n' "$target_user" >&2
  exit 1
fi

apt-get update
apt-get install -y gpiod python3-libgpiod python3-spidev python3-pil

getent group gpio >/dev/null || groupadd --system gpio
getent group spi >/dev/null || groupadd --system spi
usermod -aG gpio "$target_user"
usermod -aG spi "$target_user"

install -o root -g root -m 0644 /dev/stdin /etc/udev/rules.d/60-rubikpi-gpio.rules <<'RULES'
# RUBIK Pi 3 GPIO character devices. Membership in gpio grants GPIO control.
SUBSYSTEM=="gpio", KERNEL=="gpiochip*", GROUP="gpio", MODE="0660"
RULES

install -o root -g root -m 0644 /dev/stdin /etc/udev/rules.d/60-rubikpi-spi.rules <<'RULES'
# RUBIK Pi 3 40-pin header SPI character device.
SUBSYSTEM=="spidev", KERNEL=="spidev*", GROUP="spi", MODE="0660"
RULES

udevadm control --reload-rules
udevadm trigger --subsystem-match=gpio
udevadm trigger --subsystem-match=spidev

# Apply the same ownership immediately in case this udev version does not
# replay permissions for already-created character devices.
chgrp gpio /dev/gpiochip*
chmod 0660 /dev/gpiochip*
if compgen -G '/dev/spidev*' >/dev/null; then
  chgrp spi /dev/spidev*
  chmod 0660 /dev/spidev*
fi

printf '\nGPIO setup complete. Device permissions:\n'
ls -l /dev/gpiochip*
printf '\nGPIO controllers (verified with gpio group):\n'
runuser -u "$target_user" --group gpio -- gpiodetect
printf '\nSPI devices:\n'
ls -l /dev/spidev* 2>/dev/null || true
printf '\nLog out and reconnect once so the gpio and spi groups apply to normal shells.\n'
