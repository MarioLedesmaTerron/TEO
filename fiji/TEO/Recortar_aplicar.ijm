// Aplica regiones.csv a una carpeta: borra lo que sobra y recorta a la caja. Guarda cajas.csv para poder volver a las coordenadas originales.
// Una region vale para todas las imagenes cuyo nombre empieza por ella, es decir, para todos los canales del mismo tiempo.
#@ File (label="Carpeta de imagenes", style="directory") entrada
#@ File (label="regiones.csv") regiones
#@ File (label="Guardar en", style="directory") salida
#@ Boolean (label="Misma caja para toda la carpeta (series temporales)", value=true) comun
#@ Integer (label="Margen (pixeles)", value=0, min=0) margen

if (File.getName(entrada) == File.getName(salida) && File.getParent(entrada) == File.getParent(salida)) exit("Guarda en otra carpeta: aqui pisarias los originales.");
setBatchMode(true);
setBackgroundColor(0, 0, 0);
R = split(File.openAsString(regiones), "\n");
F = Array.sort(getFileList(entrada));
File.makeDirectory(salida);
cajas = salida + "/cajas.csv";
if (File.exists(cajas)) File.delete(cajas);
File.append("imagen,x,y,z,ancho,alto,planos", cajas);
G = newArray(1e9, 1e9, 1e9, -1, -1, -1);         // caja comun: x0 y0 z0 x1 y1 z1
hechas = 0; faltan = 0;
for (paso = 1 - comun; paso < 2; paso++) {       // con caja comun hay una pasada previa que solo la calcula
	for (i = 0; i < F.length; i++) {
		m = toLowerCase(F[i]);
		if (!endsWith(m, ".tif") && !endsWith(m, ".tiff")) continue;
		nombre = File.getNameWithoutExtension(F[i]);
		rxy = region(R, nombre, "XY"); rxz = region(R, nombre, "XZ");
		if (rxy < 0 && rxz < 0) { if (paso == 1) { faltan++; print("Sin region: " + F[i]); } continue; }
		open(entrada + "/" + F[i]);
		id = getImageID();
		Stack.getDimensions(w, h, nc, nz, nt);
		B = newArray(0, 0, 0, w - 1, h - 1, nz - 1);
		if (rxy >= 0) {
			seleccionar(R[rxy]);
			que = borra(R[rxy]);
			if (que == "fuera") {
				getSelectionBounds(x, y, a, b);
				B[0] = maxOf(B[0], floor(x)); B[1] = maxOf(B[1], floor(y)); B[3] = minOf(B[3], Math.ceil(x + a) - 1); B[4] = minOf(B[4], Math.ceil(y + b) - 1);
				if (paso == 1) run("Clear Outside", "stack");
			} else if (paso == 1) run("Clear", "stack");
			run("Select None");
		}
		if (rxz >= 0) {
			newImage("xz", "8-bit black", w, nz, 1);
			seleccionar(R[rxz]);
			que = borra(R[rxz]);
			fuera = 0;
			if (que == "fuera") fuera = 1;
			if (fuera) {
				getSelectionBounds(x, y, a, b);
				B[0] = maxOf(B[0], floor(x)); B[2] = maxOf(B[2], floor(y)); B[3] = minOf(B[3], Math.ceil(x + a) - 1); B[5] = minOf(B[5], Math.ceil(y + b) - 1);
			}
			if (paso == 1) {
				setColor(255); fill(); run("Select None");
				for (z = 1; z <= nz; z++) {
					selectImage("xz");
					fila = newArray(w);
					for (x = 0; x < w; x++) { v = 0; if (getPixel(x, z - 1) > 0) v = 1; if (v != fuera) fila[x] = 1; }       // 1 = se borra
					selectImage(id);
					x = 0;
					while (x < w) {
						if (fila[x] == 0) { x++; continue; }
						x0 = x;
						while (x < w && fila[minOf(x, w - 1)] == 1) x++;
						makeRectangle(x0, 0, x - x0, h);
						for (t = 1; t <= nt; t++) for (c = 1; c <= nc; c++) {
							if (nc * nt > 1) Stack.setPosition(c, z, t); else setSlice(z);
							run("Clear", "slice");
						}
					}
				}
			}
			selectImage("xz"); close(); selectImage(id); run("Select None");
		}
		if (B[3] < B[0] || B[4] < B[1] || B[5] < B[2]) exit("La region de " + nombre + " queda fuera de la imagen.");
		if (paso == 0) {
			for (k = 0; k < 3; k++) { G[k] = minOf(G[k], B[k]); G[k + 3] = maxOf(G[k + 3], B[k + 3]); }
			close();
			continue;
		}
		if (comun) B = Array.copy(G);
		tope = newArray(w, h, nz);
		for (k = 0; k < 3; k++) { B[k] = maxOf(0, B[k] - margen * (k < 2)); B[k + 3] = minOf(tope[k] - 1, B[k + 3] + margen * (k < 2)); }
		makeRectangle(B[0], B[1], B[3] - B[0] + 1, B[4] - B[1] + 1);
		rango = "" + (B[2] + 1) + "-" + (B[5] + 1);       // los planos se cuentan desde 1
		if (nc * nt == 1) op = "title=corte duplicate range=" + rango;
		else {
			op = "title=corte duplicate";
			if (nc > 1) op = op + " channels=1-" + nc;
			if (nz > 1) op = op + " slices=" + rango;
			if (nt > 1) op = op + " frames=1-" + nt;
		}
		run("Duplicate...", op);
		saveAs("Tiff", salida + "/" + nombre + ".tif");
		close();
		selectImage(id); close();
		File.append(nombre + "," + B[0] + "," + B[1] + "," + B[2] + "," + (B[3] - B[0] + 1) + "," + (B[4] - B[1] + 1) + "," + (B[5] - B[2] + 1), cajas);
		hechas++;
		showProgress(i, F.length);
	}
}
print("Hecho. Recortar_aplicar: " + hechas + " imagenes recortadas, " + faltan + " sin region");

// Fila de la region mas especifica cuyo nombre es el principio del de la imagen (img_t1 no vale para img_t10). -1 = no hay.
function region(R, nombre, vista) {
	mejor = -1; largo = 0;
	for (r = 1; r < R.length; r++) {
		P = split(R[r], ",");
		if (P.length < 4 || P[1] != vista || lengthOf(P[0]) <= largo || !startsWith(nombre, P[0])) continue;
		if (lengthOf(nombre) > lengthOf(P[0]) && matches(substring(nombre, lengthOf(P[0]), lengthOf(P[0]) + 1), "[A-Za-z0-9]")) continue;
		mejor = r; largo = lengthOf(P[0]);
	}
	return mejor;
}
function borra(fila) { P = split(fila, ","); return P[2]; }
function seleccionar(fila) {
	P = split(fila, ",");
	N = split(String.trim(P[3]), " ");
	xs = newArray(N.length / 2); ys = newArray(N.length / 2);
	for (k = 0; k < xs.length; k++) { xs[k] = round(parseFloat(N[2 * k])); ys[k] = round(parseFloat(N[2 * k + 1])); }
	makeSelection("polygon", xs, ys);
}
