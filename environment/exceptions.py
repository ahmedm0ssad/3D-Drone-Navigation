class DroneNavigationError(Exception):
    """Base exception for the navigation system"""
    pass


class PathfindingError(DroneNavigationError):
    """Raised when path finding fails"""
    pass


class WorldConfigurationError(DroneNavigationError):
    """Raised for invalid world configurations"""
    pass
