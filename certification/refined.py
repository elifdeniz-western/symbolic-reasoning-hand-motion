"""Intersect algebraically equivalent enclosures; all domains stay unchanged.

For n (not necessarily unit), parent u, child v, define
N2=n.n, U=u.u, V=v.v, A=u.n, B=v.n, D=u.v, h=u x n,
H2=h.h, C=N2*D-A*B. Exact identities:
  H2=N2*U-A*A; C=(u x n).(v x n);
  h.(u x v)=U*B-A*D;
  ||proj_span(n,u)(v)||^2=B^2/N2+C^2/(N2*H2).
The last identity uses the orthonormal basis n/sqrt(N2) and
(N2*u-A*n)/sqrt(N2*H2); it is used only after H2>0 is proved.
Intersecting valid enclosures cannot remove any realizable value.
"""
from certification import constrained as old
from certification.affine import EmptyDomain, Symbols, intersect
from validation.remainder.Certified_interval_arithmetic import Interval

VERSION = "constrained-affine-equivalent-enclosures-v2"
dot, cross, square_norm, record, require = old.dot, old.cross, old.square_norm, old.record, old.require


def cross_norm_squared(u, n, u2, n2):
    """Lagrange identity, both sides enclosed independently and intersected."""
    direct = square_norm(cross(u, n))
    alternative = n2*u2 - dot(u, n).square()
    return direct.cap(alternative.bound)


class Context(old.Context):
    def leaf(self, box):
        report = {}
        try:
            box = self.contract(box)
            points, symbols = self.forms(box), Symbols(self.bits)
            n, report["palm"] = self.normal(points, symbols)
            n2 = square_norm(n)
            seg = lambda pair: self.segment(points, pair)
            preferred = cross(seg((0,17)), seg((0,5)))
            if self.handedness == "right":
                preferred = [-x for x in preferred]
            require(dot(n,preferred).bound.lo > 0, "Handed normal orientation is not certified.")
            require(square_norm(preferred).bound.lo > self.eps**2, "Preferred normal is degenerate.")
            for length in self.lengths.values():
                require(length.lo > self.eps/self.threshold, "Edge normalization is not certified.")
            for pair in ((0,5),(0,9),(0,13),(0,17),(1,2)):
                vector=seg(pair)
                length2=self.length_squared(vector,pair)
                projection=cross_norm_squared(vector,n,length2,n2)
                require(projection.bound.lo > (self.eps/self.threshold)**2*n2.bound.hi,
                        "Descriptive palm projection is not certified.")
            u,v = seg(self.parent),seg(self.child)
            u2,v2 = self.length_squared(u,self.parent),self.length_squared(v,self.child)
            h=cross(u,n)
            h2=cross_norm_squared(u,n,u2,n2)
            parent_ratio_lower=h2.bound.lo/(u2.bound.hi*n2.bound.hi)
            require(parent_ratio_lower >= self.threshold**2, "Parent observability is not certified.")
            require(h2.bound.lo > self.eps**2*n2.bound.hi, "Parent projection could vanish.")
            A,B,D=dot(u,n),dot(v,n),dot(u,v)
            C=(n2*D-A*B).cap(dot(h,cross(v,n)).bound)
            if self.key[1]=="aa":
                child_h2=cross_norm_squared(v,n,v2,n2)
                child_ratio_lower=child_h2.bound.lo/(v2.bound.hi*n2.bound.hi)
                child_projection_lower=child_h2.bound.lo/n2.bound.hi
                child_method="palm projection via intersected Lagrange identity"
            else:
                denominator_lower=v2.bound.lo*h2.bound.lo
                require(denominator_lower>0, "Child hinge-plane denominator could vanish.")
                original_lower=1-dot(v,h).square().bound.hi/denominator_lower
                # All denominators positive. Lower bounds of squares divided
                # by upper denominator bounds give a rigorous lower bound.
                planar_lower=(B.bound.square().lo/n2.bound.hi
                              +C.bound.square().lo/(n2.bound.hi*h2.bound.hi))
                child_ratio_lower=max(original_lower, planar_lower/v2.bound.hi)
                child_projection_lower=max(original_lower*v2.bound.lo, planar_lower)
                child_method="maximum of complement and orthogonal-component lower bounds"
            require(child_projection_lower>self.eps**2, "Child projection could vanish.")
            require(child_ratio_lower >= self.threshold**2, "Child observability is not certified.")
            if self.key[1]=="aa":
                sine=symbols.sqrt(n2)*dot(n,cross(u,v))
                cosine=C
                formula="atan2(norm(n)*n.(u x v), (n.n)*(u.v)-(u.n)*(v.n))"
            elif self.projected:
                sine=symbols.sqrt(h2)*B
                cosine=C
                formula="atan2(norm(u x n)*(n.v), (n.n)*(u.v)-(u.n)*(v.n))"
            else:
                sine=dot(h,cross(u,v)).cap((u2*B-A*D).bound)
                cosine=symbols.sqrt(h2)*D
                formula="atan2((u x n).(u x v), norm(u x n)*(u.v))"
            enclosure,branch=old.atan2_general_degrees(sine.bound,cosine.bound)
            if self.key[1]=="aa" and self.handedness=="left":
                enclosure=-enclosure
            low,high=self.rom
            safe=(enclosure.lo>=low and enclosure.hi<=high) if self.within else (enclosure.hi<low or enclosure.lo>high)
            report.update(angle_range_deg=record(enclosure),branch=branch,formula=formula,
                          parent_ratio_squared_lower=str(parent_ratio_lower),
                          child_ratio_squared_lower=str(child_ratio_lower),
                          child_projection_squared_lower=str(child_projection_lower),
                          child_bound_method=child_method,sine=record(sine.bound),cosine=record(cosine.bound),
                          status="SAFE" if safe else "UNRESOLVED")
            if not safe:
                report["reason"]="Angle enclosure does not exclude a classification reversal."
        except EmptyDomain as error:
            report.update(status="INFEASIBLE",reason=str(error))
        except (old.pilot.NotCertified,ZeroDivisionError,ValueError) as error:
            report.update(status="UNRESOLVED",reason=str(error))
        return box,report


def evaluate(inputs, *, max_nodes=31, bits=80):
    require(max_nodes>=1,"At least one node is required.")
    context=Context(inputs,bits)
    pending=[("",context.root())]
    nodes=[]
    safe=0
    infeasible=0
    while pending and len(nodes)<max_nodes:
        address,box=pending.pop()
        contracted,report=context.leaf(box)
        item={"address":address,**report}
        if report["status"]=="SAFE":
            safe+=1
        elif report["status"]=="INFEASIBLE":
            infeasible+=1
        elif len(nodes)+len(pending)+3<=max_nodes:
            k=context.split_coordinate(contracted,report["reason"])
            middle=contracted[k].midpoint
            left,right=list(contracted),list(contracted)
            left[k]=Interval(contracted[k].lo,middle,bits=bits)
            right[k]=Interval(middle,contracted[k].hi,bits=bits)
            item.update(status="SPLIT",coordinate=k,midpoint=str(middle))
            pending.extend(((address+"1",right),(address+"0",left)))
        nodes.append(item)
    unresolved=sum(n["status"]=="UNRESOLVED" for n in nodes)+len(pending)
    return {"status":"CERTIFIED" if unresolved==0 and safe>0 else "UNRESOLVED",
            "version":VERSION,"bits":bits,"max_nodes":max_nodes,"nodes_visited":len(nodes),
            "safe_leaves":safe,"infeasible_leaves":infeasible,"unresolved_leaves":unresolved,"nodes":nodes}
