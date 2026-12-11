
class Car:
    def __init__(self, Mass, Color, Shape = 'round'):
        self.Mass = Mass
        self.Color = Color
        self.Shape = Shape

    def return_mass(self):
        pass

class Sedan(Car):
    def __init__(self, Mass, Color, Shape, Wheels = '4'):
        super().__init__(Mass, Color, Shape)
        self.Wheels = Wheels

Honda = Sedan(80, 'Black', 'round')
Cruiser = Car(90, 'Red', 'square')
print(Honda)
