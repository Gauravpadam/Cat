"""Cat animator module - displays an orange cat that speaks with audio amplitude.

This module provides a pygame-based animated cat that moves its mouth
based on audio amplitude values.
"""

import os
import queue
import threading
import time
from typing import Optional

import pygame


class CatAnimator:
    """Animated orange cat that moves mouth based on amplitude.
    
    The cat has 3 mouth states:
    - closed (amplitude < 0.1)
    - half open (0.1 <= amplitude < 0.4)
    - open (amplitude >= 0.4)
    
    Note: On macOS, pygame must run in the main thread. Use run_main_loop()
    in the main thread and run your agent logic in a background thread.
    """
    
    WINDOW_SIZE = (300, 300)
    BG_COLOR = (240, 240, 240)
    
    # Amplitude thresholds
    THRESHOLD_HALF = 0.1
    THRESHOLD_OPEN = 0.4
    
    def __init__(self, assets_dir: Optional[str] = None) -> None:
        """Initialize the cat animator.
        
        Args:
            assets_dir: Directory containing cat sprite images.
                       If None, uses programmatic drawing.
        """
        self._assets_dir = assets_dir
        self._amplitude = 0.0
        self._running = False
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        
        # Pygame objects (initialized in run_main_loop)
        self._screen = None
        self._sprites: dict[str, pygame.Surface] = {}
        self._use_sprites = False
    
    def set_amplitude(self, value: float) -> None:
        """Set the current amplitude value (thread-safe).
        
        Args:
            value: Amplitude from 0.0 to 1.0
        """
        with self._lock:
            self._amplitude = max(0.0, min(1.0, value))
    
    def stop(self) -> None:
        """Signal the animator to stop."""
        self._stop_event.set()
        self._running = False
    
    def _load_sprites(self) -> bool:
        """Try to load sprite images from assets directory."""
        if not self._assets_dir or not os.path.exists(self._assets_dir):
            return False
        
        sprite_files = {
            "closed": "cat_mouth_closed.png",
            "half": "cat_mouth_half.png",
            "open": "cat_mouth_open.png",
        }
        
        try:
            for key, filename in sprite_files.items():
                path = os.path.join(self._assets_dir, filename)
                if os.path.exists(path):
                    img = pygame.image.load(path)
                    self._sprites[key] = pygame.transform.scale(img, self.WINDOW_SIZE)
                else:
                    return False
            return True
        except Exception as e:
            print(f"Failed to load sprites: {e}")
            return False
    
    def _draw_cat(self, mouth_state: str) -> None:
        """Draw the cat programmatically."""
        self._screen.fill(self.BG_COLOR)
        
        w, h = self.WINDOW_SIZE
        cx, cy = w // 2, h // 2
        
        # Colors
        orange = (255, 165, 0)
        black = (0, 0, 0)
        white = (255, 255, 255)
        pink = (255, 182, 193)
        
        # Head
        pygame.draw.circle(self._screen, orange, (cx, cy), 100)
        
        # Ears
        pygame.draw.polygon(self._screen, orange, [(cx - 80, cy - 60), (cx - 50, cy - 120), (cx - 20, cy - 60)])
        pygame.draw.polygon(self._screen, pink, [(cx - 70, cy - 65), (cx - 50, cy - 100), (cx - 30, cy - 65)])
        pygame.draw.polygon(self._screen, orange, [(cx + 80, cy - 60), (cx + 50, cy - 120), (cx + 20, cy - 60)])
        pygame.draw.polygon(self._screen, pink, [(cx + 70, cy - 65), (cx + 50, cy - 100), (cx + 30, cy - 65)])
        
        # Eyes
        pygame.draw.circle(self._screen, white, (cx - 35, cy - 20), 20)
        pygame.draw.circle(self._screen, white, (cx + 35, cy - 20), 20)
        pygame.draw.circle(self._screen, black, (cx - 35, cy - 20), 10)
        pygame.draw.circle(self._screen, black, (cx + 35, cy - 20), 10)
        
        # Nose
        pygame.draw.polygon(self._screen, pink, [(cx, cy + 10), (cx - 10, cy + 25), (cx + 10, cy + 25)])
        
        # Whiskers
        for offset in [-15, 0, 15]:
            pygame.draw.line(self._screen, black, (cx - 30, cy + 30 + offset), (cx - 80, cy + 25 + offset), 2)
            pygame.draw.line(self._screen, black, (cx + 30, cy + 30 + offset), (cx + 80, cy + 25 + offset), 2)
        
        # Mouth
        if mouth_state == "closed":
            pygame.draw.line(self._screen, black, (cx - 20, cy + 45), (cx + 20, cy + 45), 3)
        elif mouth_state == "half":
            pygame.draw.ellipse(self._screen, black, (cx - 15, cy + 40, 30, 15))
            pygame.draw.ellipse(self._screen, pink, (cx - 12, cy + 43, 24, 9))
        else:
            pygame.draw.ellipse(self._screen, black, (cx - 20, cy + 35, 40, 30))
            pygame.draw.ellipse(self._screen, pink, (cx - 16, cy + 40, 32, 20))
    
    def _get_mouth_state(self) -> str:
        """Get mouth state based on current amplitude."""
        with self._lock:
            amp = self._amplitude
        
        if amp < self.THRESHOLD_HALF:
            return "closed"
        elif amp < self.THRESHOLD_OPEN:
            return "half"
        else:
            return "open"
    
    def run_main_loop(self) -> None:
        """Run the pygame main loop. MUST be called from main thread on macOS."""
        pygame.init()
        
        self._screen = pygame.display.set_mode(self.WINDOW_SIZE)
        pygame.display.set_caption("Cat")
        
        self._use_sprites = self._load_sprites()
        self._running = True
        
        clock = pygame.time.Clock()
        
        while self._running and not self._stop_event.is_set():
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self._running = False
                    self._stop_event.set()
                    break
            
            if not self._running:
                break
            
            mouth_state = self._get_mouth_state()
            
            if self._use_sprites and mouth_state in self._sprites:
                self._screen.blit(self._sprites[mouth_state], (0, 0))
            else:
                self._draw_cat(mouth_state)
            
            pygame.display.flip()
            clock.tick(30)
        
        pygame.quit()
