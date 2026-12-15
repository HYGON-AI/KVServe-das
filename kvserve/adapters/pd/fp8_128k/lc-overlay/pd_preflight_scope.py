"""Keep short-request diagnostic checks out of long-request tail packets."""
from collections import OrderedDict

class PreflightScope:
    def __init__(self,capacity=4096):
        self.capacity=capacity;self.long_rooms=OrderedDict()
    def enabled(self,room,pages):
        if pages>8:
            self.long_rooms[room]=None
            self.long_rooms.move_to_end(room)
            while len(self.long_rooms)>self.capacity:self.long_rooms.popitem(last=False)
            return False
        return room not in self.long_rooms
