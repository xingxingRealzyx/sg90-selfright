"""Serviceable SG90 cartridge for the integrated three-link housing. All units mm.

The stock ear screw centres are h=-19.45 and +8.05. Remove the rear lid, take
out the two M2 ear screws and withdraw the motor backwards along -v. At both
hinges the local +v points toward the horn, u is the casing's 12.2 mm width,
and h is elevation from the spline. The segment below joins the housing at its
base land, u[-5,5] v[-5,3] h[-24.6,-22.4].
"""
from math import sqrt


class _Features:
    def __init__(self, name, axis, z):
        self.name = name
        self.axis = axis
        self.z = z
        self.commands = []

    def point(self, u, v, h):
        return [u, v, self.z + h] if self.axis == 'Y' else [v, -u, self.z + h]

    def cmd(self, kind, **params):
        self.commands.append({'command': kind, 'params': params})

    def solid(self, kind, label, op, **params):
        target = {'body_name': self.name} if op == 'new' else {'targets': [self.name]}
        self.cmd('solid.' + kind, name=self.name + ' ' + label, operation=op, **target, **params)

    def box(self, label, a, b, op='cut'):
        a, b = self.point(*a), self.point(*b)
        size = [abs(i-j) for i, j in zip(a, b)]
        self.solid('box', label, op, corner=[min(i,j) for i,j in zip(a,b)],
                   length=size[0], width=size[1], height=size[2])

    def bore(self, label, u, h, v0, v1, radius, op='cut'):
        self.solid('cylinder', label, op, base=self.point(u,v0,h), axis=self.axis,
                   radius=radius, height=v1-v0)

    def contour(self, v, half_width, bottom, crown, corner, index, label):
        # A cylindrical crown in the plane of motion. The lower fillets meet a
        # flat underside that can merge into the foot or middle segment.
        name = self.name + ' ' + label + ' section ' + str(index)
        xdir = [1,0,0] if self.axis == 'Y' else [0,-1,0]
        self.cmd('sketch.create', name=name,
                 plane={'origin': self.point(0,v,0), 'x_dir': xdir, 'y_dir':[0,0,1]})
        w, r = half_width, corner
        rise = crown - w
        d = r/sqrt(2)
        def line(a,b):
            self.cmd('sketch.line', points=[a,b])
        def arc(a,m,b):
            self.cmd('sketch.arc.three_point', start=a, through=m, end=b)
        line([-w+r,bottom],[w-r,bottom])
        arc([w-r,bottom],[w-r+d,bottom+r-d],[w,bottom+r])
        line([w,bottom+r],[w,rise])
        arc([w,rise],[0,crown],[-w,rise])
        line([-w,rise],[-w,bottom+r])
        arc([-w,bottom+r],[-w+r-d,bottom+r-d],[-w+r,bottom])
        self.cmd('sketch.finish')
        return {'sketch': name}

    def skin(self, stations, op='new', label='arched skin'):
        profiles=[self.contour(*s,i,label) for i,s in enumerate(stations)]
        self.solid('loft',label,op,sections=profiles)

    def color(self, color):
        self.cmd('appearance.assign', bodies=[self.name], color=color,
                 pbr={'roughness':.57,'metallic':0.0,'dielectric_ior':1.53})


def _housing(p):
    p.skin([(-13.45,10.12,-24.15,13.45,4.40),
            (-4.80,10.20,-24.15,13.48,4.45),
            (5.90,10.15,-24.15,13.45,4.45),
            (9.60,9.92,-24.02,13.18,4.35),
            (10.70,9.27,-23.55,12.60,4.15)])
    # Uniform sidewall and front diaphragm. Add the four local screw seats
    # after hollowing, so a thick mass of PETG never surrounds the motor.
    p.skin([(-13.65,8.43,-22.50,11.70,3.05),
            (8.62,8.43,-22.50,11.70,3.05)], 'cut', 'hollow interior')
    for h in (-19.45,8.05):
        p.bore('front ear screw seat',0,h,4.80,9.45,2.40,'join')
    for u in (-8.40,8.40):
        p.bore('lid screw boss',u,-9.8,-13.45,-6.95,1.63,'join')
    p.box('segment joining land',[-5,-5,-24.6],[5,3,-22.4],'join')

    # The wide outer-ear envelope opens all the way to the back. Only the two
    # forward screw seats project into it, immediately in front of the ears.
    p.box('motor removal path',[-6.52,-22,-17.62],[6.52,7.73,6.22])
    p.box('two ear removal paths',[-6.11,-22,-22.15],[6.11,4.80,10.77])
    p.bore('stock output hub clearance',0,0,7.15,12.0,5.15)
    for h in (-19.45,8.05):
        p.bore('M2 ear fixing pilot',0,h,4.77,10.0,.82)
    for u in (-8.40,8.40):
        p.bore('M1.6 rear lid pilot',u,-9.80,-14.0,-8.0,.64)

    # The lead leaves the rear of the motor through a service notch split
    # between lid and casing. It allows a 3.1 x 5 mm plug-free cable bundle.
    p.box('lower cable relief',[-3.25,-15,-25.2],[3.25,-10.05,-16.10])
    p.color('#F2EEE5')


def _lid(p):
    p.skin([(-17.44,9.67,-23.30,12.48,4.28),
            (-16.70,9.98,-23.87,13.10,4.36),
            (-15.55,10.11,-24.12,13.42,4.40),
            (-13.62,10.12,-24.15,13.45,4.40)])
    p.skin([(-15.76,8.28,-22.20,11.12,3.05),
            (-13.40,8.42,-22.46,11.60,3.05)], 'cut', 'inner lid face')
    for u in (-8.40,8.40):
        p.bore('lid screw reinforcement',u,-9.8,-16.16,-13.62,1.63,'join')
    # Rectangular relief tolerates the corners of real SG90 cases.
    p.box('rear motor cavity',[-6.52,-15.40,-17.62],[6.52,-12.0,6.22])
    for u in (-8.40,8.40):
        p.bore('M1.6 lid clearance',u,-9.80,-18.4,-13.2,.91)
    p.box('hidden cable exit',[-3.25,-16.45,-25.2],[3.25,-13.4,-15.7])
    p.color('#F2EEE5')


def _servo(p):
    p.box('case',[-6.1,-15.0,-17.2],[6.1,7.3,5.8],'new')
    p.box('stock mounting ears',[-5.8,2.8,-21.8],[5.8,4.8,10.4],'join')
    for h in (-19.45,8.05):
        p.bore('stock mounting hole',0,h,2.4,5.1,1.2)
    p.bore('output hub',0,0,6.50,9.50,4.75,'join')
    p.bore('splined shaft envelope',0,0,9.30,11.65,2.35,'join')
    p.color('#5178AB')


def _horn(p):
    p.box('double arm',[-2.45,11.7,-12.35],[2.45,13.6,12.35],'new')
    p.bore('stock horn boss',0,0,9.65,13.6,3.2,'join')
    p.bore('spline socket',0,0,9.5,11.75,2.45)
    p.bore('stock centre screw',0,0,9.3,14.1,.95)
    for h in (-10,-8,8,10):
        p.bore('horn pilot',0,h,11.4,13.9,.55)
    p.color('#D1CCC4')


def build_joint(suffix, axis, z):
    """Return named SolidCraft command lists in the standing assembly frame."""
    if axis not in ('X','Y'):
        raise ValueError('Expected X or Y as the positive output shaft axis')
    result={}
    for role,fn in [('housing',_housing),('lid',_lid),('servo',_servo),('horn',_horn)]:
        f=_Features(suffix+'_'+role,axis,z)
        fn(f)
        result[f.name]=f.commands
    return result
