function write_pvd(pvd_filename, vtu_files, times)
fid = fopen(pvd_filename, 'w'); assert(fid>0);
fprintf(fid,'<?xml version="1.0"?>\n<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">\n');
fprintf(fid,'  <Collection>\n');
for i=1:numel(times)
    if strlength(vtu_files(i))>0
        fprintf(fid,'    <DataSet timestep="%.16g" group="" part="0" file="%s"/>\n', times(i), vtu_files(i));
    end
end
fprintf(fid,'  </Collection>\n</VTKFile>\n');
fclose(fid);
end