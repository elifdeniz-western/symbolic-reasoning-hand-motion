"""Intersect affine enclosures with exact Euclidean-ball support bounds.

The coordinate noise xi_k denotes (delta_k-m_k)/w_k on the current box.
Thus c+sum(a_k xi_k) = c-sum(a_k m_k/w_k)+sum(g_k delta_k),
where g_k=a_k/w_k. Each landmark satisfies ||delta_i|| <= r, so its
linear contribution is enclosed by +/-r*||g_i||. Auxiliary noises retain
their independent [-1,1] bounds. Interval remainders are added unchanged.
This is a second valid enclosure, not an empirical Taylor remainder.
"""
from fractions import Fraction as F
from certification import refined as old
from certification.affine import Symbols, intersect
from validation.remainder.Certified_interval_arithmetic import Interval


def support(form, box, radius):
    centre=form.c
    g=[F(0)]*63
    auxiliary=F(0)
    for k,a in form.a.items():
        if k>=63:
            auxiliary+=abs(a)
        else:
            assert box[k].radius>0, 'A zero-width coordinate cannot carry input noise.'
            g[k]=a/box[k].radius
            centre-=g[k]*box[k].midpoint
    width=auxiliary
    for i in range(21):
        width+=radius*Interval.point(sum(g[3*i+j]**2 for j in range(3)),bits=form.bits).sqrt().hi
    return intersect(form.bound,Interval(centre-width,centre+width,bits=form.bits)+form.rem)


class Context(old.Context):
    def leaf(self,box):
        box,report=super().leaf(box)
        # Reuse all previously proved observability/normalization obligations.
        if 'angle_range_deg' not in report:
            return box,report
        points,symbols=self.forms(box),Symbols(self.bits)
        n,_=self.normal(points,symbols)
        cap=lambda x:x.cap(support(x,box,self.r))
        dot,cross=old.dot,old.cross
        n2=cap(old.square_norm(n))
        u,v=self.segment(points,self.parent),self.segment(points,self.child)
        u2=cap(self.length_squared(u,self.parent))
        v2=cap(self.length_squared(v,self.child))
        h=cross(u,n)
        h2=cap(old.cross_norm_squared(u,n,u2,n2))
        A,B,D=cap(dot(u,n)),cap(dot(v,n)),cap(dot(u,v))
        C=cap((n2*D-A*B).cap(dot(h,cross(v,n)).bound))
        if self.key[1]=='aa':
            sine=cap(symbols.sqrt(n2)*dot(n,cross(u,v)))
            cosine=C
        elif self.projected:
            sine=cap(symbols.sqrt(h2)*B)
            cosine=C
        else:
            sine=cap(dot(h,cross(u,v)).cap((u2*B-A*D).bound))
            cosine=cap(symbols.sqrt(h2)*D)
        enclosure,branch=old.old.atan2_general_degrees(sine.bound,cosine.bound)
        if self.key[1]=='aa' and self.handedness=='left':
            enclosure=-enclosure
        previous=report['angle_range_deg']
        prior=Interval(F(previous['lower_exact']),F(previous['upper_exact']),bits=self.bits)
        enclosure=intersect(prior,enclosure)
        lo,hi=self.rom
        safe=(enclosure.lo>=lo and enclosure.hi<=hi) if self.within else (enclosure.hi<lo or enclosure.lo>hi)
        report=dict(report,angle_range_deg=old.record(enclosure),box_only_angle_range_deg=previous,
                    ball_sine=old.record(sine.bound),ball_cosine=old.record(cosine.bound),
                    ball_branch=branch,status='SAFE' if safe else 'UNRESOLVED')
        return box,report
